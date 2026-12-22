
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

import hashlib
import json
import shutil
import pandas as pd

from .adaptive_database import (
    ROOT,
    OBSERVATIONS,
    get_connection,
    initialize_database
)

from .custom_prediction_service import (
    predict_custom_species
)


KNOWN_SPECIES = [
    "Asian Koel",
    "Common Myna",
    "House Crow",
    "Indian Peafowl",
    "Rose-ringed Parakeet"
]

SPECIAL_LABELS = [
    "environmental_noise",
    "unknown_species"
]

FORMATS = {
    ".jpg": "image",
    ".jpeg": "image",
    ".png": "image",
    ".webp": "image",
    ".wav": "audio",
    ".mp3": "audio",
    ".flac": "audio",
    ".ogg": "audio"
}


def current_time():

    return datetime.now(
        timezone.utc
    ).isoformat()


def calculate_file_hash(file_path):

    digest = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


# ==========================================
# PROTECT EXISTING DATASET SPLITS
# ==========================================

def check_existing_dataset(file_hash):

    for split in [
        "train",
        "validation",
        "test",
        "unknown_test"
    ]:

        path = (
            ROOT / "datasets/splits"
            / f"{split}.csv"
        )

        if not path.exists():

            raise ValueError(
                f"Required split manifest missing: {split}"
            )

        data = pd.read_csv(path)

        if "sha256" not in data.columns:

            raise ValueError(
                f"SHA256 column missing in {split}"
            )

        if data["sha256"].astype(str).eq(
            file_hash
        ).any():

            return split

    return None


# ==========================================
# ACTIVE LEARNING PRIORITY
# ==========================================

def calculate_priority(prediction):

    confidence = float(
        prediction["confidence"]
    )

    margin = float(
        prediction["confidence_margin"]
    )

    status = prediction["status"]

    status_weights = {
        "unknown_candidate": 1.0,
        "ambiguous": 0.9,
        "known_species": 0.2,
        "environmental_noise": 0.1
    }

    status_weight = status_weights.get(
        status, 0.5
    )

    priority = (
        0.45 * (1 - confidence)
        + 0.30 * (1 - margin)
        + 0.25 * status_weight
    )

    return round(
        min(1.0, max(0.0, priority)),
        4
    )


# ==========================================
# REGISTER NEW OBSERVATION
# ==========================================

def register_observation(
    file_path,
    original_filename=None
):

    initialize_database()

    file_path = Path(file_path)

    if not file_path.is_file():

        raise ValueError("File not found")

    if file_path.stat().st_size == 0:

        raise ValueError("Empty file")

    if file_path.stat().st_size > 50 * 1024 * 1024:

        raise ValueError("Maximum file size is 50 MB")

    suffix = file_path.suffix.lower()

    if suffix not in FORMATS:

        raise ValueError(
            "Unsupported file format"
        )

    modality = FORMATS[suffix]

    file_hash = calculate_file_hash(
        file_path
    )

    existing_split = check_existing_dataset(
        file_hash
    )

    if existing_split is not None:

        raise ValueError(
            f"File belongs to existing "
            f"{existing_split} dataset. "
            "Upload a new observation."
        )

    with get_connection() as connection:

        existing = connection.execute(
            """
            SELECT observation_id
            FROM observations
            WHERE file_hash = ?
            """,
            (file_hash,)
        ).fetchone()

        if existing:

            return {
                "success": True,
                "duplicate": True,
                "observation_id":
                    existing["observation_id"],
                "message":
                    "Observation already registered"
            }

    prediction = predict_custom_species(
        file_path,
        modality
    )

    observation_id = uuid4().hex

    destination = (
        OBSERVATIONS
        / f"{observation_id}{suffix}"
    )

    priority = calculate_priority(
        prediction
    )

    shutil.copy2(
        file_path,
        destination
    )

    try:

        with get_connection() as connection:

            connection.execute(
                """
                INSERT INTO observations (
                    observation_id,
                    filename,
                    file_path,
                    file_hash,
                    modality,
                    predicted_label,
                    candidate_species,
                    prediction_status,
                    confidence,
                    confidence_margin,
                    model_version,
                    prediction_json,
                    review_status,
                    priority_score,
                    created_at
                )

                VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?
                )
                """,
                (
                    observation_id,
                    Path(
                        original_filename
                        or file_path.name
                    ).name,
                    str(destination.relative_to(ROOT)),
                    file_hash,
                    modality,
                    prediction["prediction"],
                    prediction["candidate_species"],
                    prediction["status"],
                    prediction["confidence"],
                    prediction["confidence_margin"],
                    prediction["model_version"],
                    json.dumps(prediction),
                    "pending",
                    priority,
                    current_time()
                )
            )

    except Exception:

        destination.unlink(missing_ok=True)

        raise

    return {
        "success": True,
        "duplicate": False,
        "observation_id": observation_id,
        "modality": modality,
        "priority_score": priority,
        "review_status": "pending",
        "prediction": prediction
    }


# ==========================================
# SUBMIT HUMAN FEEDBACK
# ==========================================

def submit_feedback(
    observation_id,
    decision,
    reviewer,
    verified_label=None,
    notes=""
):

    initialize_database()

    reviewer = reviewer.strip()

    if not reviewer:

        raise ValueError(
            "Reviewer name is required"
        )

    if decision not in [
        "verified",
        "rejected"
    ]:

        raise ValueError(
            "Invalid review decision"
        )

    feedback_id = uuid4().hex

    with get_connection() as connection:

        connection.execute("BEGIN IMMEDIATE")

        observation = connection.execute(
            """
            SELECT *
            FROM observations
            WHERE observation_id = ?
            """,
            (observation_id,)
        ).fetchone()

        if observation is None:

            raise ValueError(
                "Observation not found"
            )

        if observation["review_status"] != "pending":

            raise ValueError(
                "Observation already reviewed"
            )

        training_eligible = 0

        if decision == "verified":

            allowed = (
                KNOWN_SPECIES + SPECIAL_LABELS
            )

            if verified_label not in allowed:

                raise ValueError(
                    "Invalid verified label"
                )

            if (
                observation["modality"] == "image"
                and verified_label == "environmental_noise"
            ):

                raise ValueError(
                    "Environmental noise is an audio label"
                )

            if verified_label != "unknown_species":

                training_eligible = 1

        else:

            verified_label = None

        connection.execute(
            """
            INSERT INTO feedback (
                feedback_id,
                observation_id,
                verified_label,
                reviewer,
                notes,
                decision,
                training_eligible,
                created_at
            )

            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                feedback_id,
                observation_id,
                verified_label,
                reviewer,
                notes,
                decision,
                training_eligible,
                current_time()
            )
        )

        connection.execute(
            """
            UPDATE observations
            SET review_status = ?
            WHERE observation_id = ?
            """,
            (
                decision,
                observation_id
            )
        )

    return {
        "success": True,
        "feedback_id": feedback_id,
        "observation_id": observation_id,
        "decision": decision,
        "verified_label": verified_label,
        "training_eligible": bool(
            training_eligible
        )
    }


# ==========================================
# ACTIVE LEARNING REVIEW QUEUE
# ==========================================

def get_review_queue(limit=100):

    initialize_database()

    limit = max(1, min(int(limit), 500))

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT
                observation_id,
                filename,
                modality,
                predicted_label,
                candidate_species,
                prediction_status,
                confidence,
                confidence_margin,
                model_version,
                priority_score,
                review_status,
                created_at

            FROM observations

            WHERE review_status = 'pending'

            ORDER BY
                priority_score DESC,
                created_at ASC

            LIMIT ?
            """,
            (limit,)
        ).fetchall()

    return [dict(row) for row in rows]


# ==========================================
# VERIFIED TRAINING DATA
# ==========================================

def get_verified_training_samples(modality):

    initialize_database()

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT
                o.observation_id,
                o.file_path,
                o.file_hash,
                o.modality,
                f.verified_label AS label,
                f.reviewer,
                f.created_at

            FROM observations o

            JOIN feedback f

            ON o.observation_id = f.observation_id

            WHERE
                o.modality = ?
                AND o.review_status = 'verified'
                AND f.training_eligible = 1
                AND f.decision = 'verified'
            """,
            (modality,)
        ).fetchall()

    return [dict(row) for row in rows]


# ==========================================
# ADAPTIVE ENGINE STATISTICS
# ==========================================

def get_adaptive_summary():

    initialize_database()

    with get_connection() as connection:

        total = connection.execute(
            "SELECT COUNT(*) FROM observations"
        ).fetchone()[0]

        pending = connection.execute(
            """
            SELECT COUNT(*)
            FROM observations
            WHERE review_status = 'pending'
            """
        ).fetchone()[0]

        verified = connection.execute(
            """
            SELECT COUNT(*)
            FROM observations
            WHERE review_status = 'verified'
            """
        ).fetchone()[0]

        rejected = connection.execute(
            """
            SELECT COUNT(*)
            FROM observations
            WHERE review_status = 'rejected'
            """
        ).fetchone()[0]

        eligible = connection.execute(
            """
            SELECT COUNT(*)
            FROM feedback
            WHERE training_eligible = 1
            """
        ).fetchone()[0]

        corrections = connection.execute(
            """
            SELECT COUNT(*)

            FROM feedback f

            JOIN observations o
            ON f.observation_id = o.observation_id

            WHERE
                f.decision = 'verified'
                AND f.verified_label
                    != o.candidate_species
            """
        ).fetchone()[0]

    return {
        "success": True,
        "total_observations": total,
        "pending_reviews": pending,
        "verified_observations": verified,
        "rejected_observations": rejected,
        "training_eligible_samples": eligible,
        "human_corrections": corrections,
        "image_training_samples": len(
            get_verified_training_samples("image")
        ),
        "audio_training_samples": len(
            get_verified_training_samples("audio")
        )
    }
