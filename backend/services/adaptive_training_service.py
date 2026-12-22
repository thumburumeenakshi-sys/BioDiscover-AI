
from datetime import datetime, timezone
from uuid import uuid4
from threading import Lock

import json
import joblib
import numpy as np

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score
)

from .adaptive_database import (
    ROOT,
    MODELS,
    REPORTS,
    get_connection,
    initialize_database
)

from .adaptive_feedback_service import (
    get_verified_training_samples,
    check_existing_dataset,
    calculate_file_hash
)

from .advanced_feature_service import (
    extract_advanced_features
)

from .custom_training_service import load_features


V2 = ROOT / "backend/storage/models/v2"

MIN_FEEDBACK = 5

TRAINING_LOCK = Lock()


def now():
    return datetime.now(timezone.utc).isoformat()


def evaluate(model, X, y):

    predictions = model.predict(X)

    species_mask = y != "environmental_noise"

    return {
        "accuracy": float(
            accuracy_score(y, predictions)
        ),

        "precision": float(
            precision_score(
                y, predictions,
                average="macro",
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y, predictions,
                average="macro",
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y, predictions,
                average="macro",
                zero_division=0
            )
        ),

        "species_accuracy": float(
            accuracy_score(
                y[species_mask],
                predictions[species_mask]
            )
        )
    }


# ==========================================
# MODEL REGISTRY
# ==========================================

def initialize_registry():

    initialize_database()

    with get_connection() as connection:

        for modality in ["image", "audio"]:

            for version in ["1.0", "2.0"]:

                directory = (
                    V2 if version == "2.0"
                    else ROOT / "backend/storage/models"
                )

                model_path = (
                    directory / f"{modality}_model.joblib"
                )

                metrics_path = (
                    directory / f"{modality}_metrics.json"
                )

                if not (
                    model_path.exists()
                    and metrics_path.exists()
                ):
                    continue

                metrics = json.loads(
                    metrics_path.read_text(
                        encoding="utf-8"
                    )
                )

                connection.execute(
                    """
                    INSERT OR IGNORE INTO model_registry (
                        registry_id,
                        model_version,
                        modality,
                        algorithm,
                        model_path,
                        metrics_json,
                        deployment_status,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        uuid4().hex,
                        version,
                        modality,
                        metrics["algorithm"],
                        str(model_path.relative_to(ROOT)),
                        json.dumps(metrics),
                        "active" if version == "1.0"
                        else "candidate",
                        now()
                    )
                )


# ==========================================
# ADAPTIVE RETRAINING
# ==========================================

def retrain_model(modality):

    if modality not in ["image", "audio"]:
        raise ValueError("Unsupported modality")

    if not TRAINING_LOCK.acquire(blocking=False):
        raise ValueError(
            "Another training run is in progress"
        )

    run_id = None

    try:

        initialize_registry()

        feedback = get_verified_training_samples(
            modality
        )

        if len(feedback) < MIN_FEEDBACK:

            return {
                "success": False,
                "status": "insufficient_feedback",
                "modality": modality,
                "verified_samples": len(feedback),
                "minimum_required": MIN_FEEDBACK,
                "additional_required":
                    MIN_FEEDBACK - len(feedback),
                "message":
                    "Collect more verified observations."
            }

        run_id = uuid4().hex

        version = f"2.1-{run_id[:8]}"

        started_at = now()

        with get_connection() as connection:

            connection.execute(
                """
                INSERT INTO training_runs (
                    run_id,
                    modality,
                    base_version,
                    candidate_version,
                    feedback_samples,
                    status,
                    started_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    modality,
                    "2.0",
                    version,
                    len(feedback),
                    "running",
                    started_at
                )
            )

        base_model = joblib.load(
            V2 / f"{modality}_model.joblib"
        )

        X_train, y_train = load_features(
            "train", modality
        )

        X_val, y_val = load_features(
            "validation", modality
        )

        new_features = []
        new_labels = []
        used_observations = []
        skipped = []

        allowed_labels = set(base_model.classes_)

        for item in feedback:

            path = ROOT / item["file_path"]

            try:

                if not path.is_file():
                    raise ValueError("Missing file")

                actual_hash = calculate_file_hash(path)

                if actual_hash != item["file_hash"]:
                    raise ValueError("File integrity failed")

                if check_existing_dataset(actual_hash):
                    raise ValueError("Dataset overlap")

                if item["label"] not in allowed_labels:
                    raise ValueError("Unsupported label")

                features = extract_advanced_features(
                    path, modality
                )

                if not np.all(np.isfinite(features)):
                    raise ValueError("Invalid features")

                new_features.append(features)
                new_labels.append(item["label"])

                used_observations.append(
                    item["observation_id"]
                )

            except Exception as error:

                skipped.append({
                    "observation_id":
                        item["observation_id"],
                    "reason": str(error)
                })

        if len(new_features) < MIN_FEEDBACK:

            raise ValueError(
                "Insufficient valid feedback samples"
            )

        X_combined = np.vstack([
            X_train,
            np.asarray(
                new_features,
                dtype=np.float32
            )
        ])

        y_combined = np.concatenate([
            y_train,
            np.asarray(new_labels)
        ])

        baseline_metrics = evaluate(
            base_model, X_val, y_val
        )

        candidate_model = clone(base_model)

        candidate_model.fit(
            X_combined,
            y_combined
        )

        candidate_metrics = evaluate(
            candidate_model,
            X_val,
            y_val
        )

        improvement = (
            candidate_metrics["f1_score"]
            - baseline_metrics["f1_score"]
        )

        validation_passed = (
            improvement > 0
            and candidate_metrics["accuracy"]
                >= baseline_metrics["accuracy"]
            and candidate_metrics["species_accuracy"]
                >= baseline_metrics["species_accuracy"]
        )

        deployment_status = (
            "candidate" if validation_passed
            else "blocked"
        )

        directory = MODELS / version

        directory.mkdir(
            parents=True,
            exist_ok=False
        )

        model_path = (
            directory / f"{modality}_model.joblib"
        )

        joblib.dump(
            candidate_model,
            model_path
        )

        base_metadata = json.loads(
            (V2 / f"{modality}_metrics.json")
            .read_text(encoding="utf-8")
        )

        report = {
            "success": True,
            "run_id": run_id,
            "modality": modality,
            "base_version": "2.0",
            "candidate_version": version,
            "algorithm": base_metadata["algorithm"],
            "original_training_samples": len(X_train),
            "feedback_samples": len(new_features),
            "training_samples": len(X_combined),
            "validation_samples": len(X_val),
            "baseline_metrics": baseline_metrics,
            "candidate_metrics": candidate_metrics,
            "f1_improvement": round(improvement, 4),
            "validation_passed": bool(validation_passed),
            "deployment_status": deployment_status,
            "automatic_deployment": False,
            "promotion_allowed": False,
            "threshold_recalibration_required": True,
            "independent_testing_required": True,
            "test_data_used": False,
            "feedback_observation_ids": used_observations,
            "skipped_feedback": skipped,
            "status": "completed",
            "started_at": started_at,
            "completed_at": now(),
            "recommendation": (
                "Candidate improved on validation data. "
                "Independent testing and open-set "
                "threshold recalibration required."
                if validation_passed
                else
                "Candidate did not meet improvement "
                "requirements. Retain existing model."
            )
        }

        report_json = json.dumps(
            report,
            indent=4,
            allow_nan=False
        )

        (directory / "metrics.json").write_text(
            report_json,
            encoding="utf-8"
        )

        (REPORTS / f"training_{run_id}.json").write_text(
            report_json,
            encoding="utf-8"
        )

        with get_connection() as connection:

            connection.execute(
                """
                UPDATE training_runs
                SET
                    feedback_samples = ?,
                    training_samples = ?,
                    status = ?,
                    baseline_metrics = ?,
                    candidate_metrics = ?,
                    report_json = ?,
                    completed_at = ?
                WHERE run_id = ?
                """,
                (
                    len(new_features),
                    len(X_combined),
                    "completed",
                    json.dumps(baseline_metrics),
                    json.dumps(candidate_metrics),
                    report_json,
                    report["completed_at"],
                    run_id
                )
            )

            connection.execute(
                """
                INSERT INTO model_registry (
                    registry_id,
                    model_version,
                    modality,
                    algorithm,
                    model_path,
                    metrics_json,
                    deployment_status,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uuid4().hex,
                    version,
                    modality,
                    base_metadata["algorithm"],
                    str(model_path.relative_to(ROOT)),
                    report_json,
                    deployment_status,
                    now()
                )
            )

        return report

    except Exception as error:

        if run_id:

            with get_connection() as connection:

                connection.execute(
                    """
                    UPDATE training_runs
                    SET
                        status = 'failed',
                        report_json = ?,
                        completed_at = ?
                    WHERE run_id = ?
                    """,
                    (
                        json.dumps({
                            "success": False,
                            "error": str(error)
                        }),
                        now(),
                        run_id
                    )
                )

        raise

    finally:

        TRAINING_LOCK.release()


# ==========================================
# TRAINING HISTORY
# ==========================================

def get_training_history():

    initialize_database()

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT *
            FROM training_runs
            ORDER BY started_at DESC
            LIMIT 50
            """
        ).fetchall()

    results = []

    for row in rows:

        item = dict(row)

        for field in [
            "baseline_metrics",
            "candidate_metrics",
            "report_json"
        ]:

            if item[field]:
                item[field] = json.loads(item[field])

        results.append(item)

    return results


# ==========================================
# MODEL VERSION HISTORY
# ==========================================

def get_model_registry():

    initialize_registry()

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT *
            FROM model_registry
            ORDER BY created_at DESC
            """
        ).fetchall()

    results = []

    for row in rows:

        item = dict(row)

        if item["metrics_json"]:

            item["metrics_json"] = json.loads(
                item["metrics_json"]
            )

        results.append(item)

    return results
