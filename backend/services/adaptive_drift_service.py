
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

import json
import numpy as np

from scipy.stats import ks_2samp

from .adaptive_database import (
    ROOT,
    REPORTS,
    get_connection,
    initialize_database
)

from .advanced_feature_service import (
    extract_advanced_features
)

from .custom_training_service import (
    load_features
)


MIN_SAMPLES = 20
MAX_SAMPLES = 100


def current_time():

    return datetime.now(
        timezone.utc
    ).isoformat()


# ==========================================
# LOAD REFERENCE TRAINING FEATURES
# ==========================================

def get_reference_features(modality):

    features, labels = load_features(
        "train",
        modality
    )

    return features


# ==========================================
# LOAD RECENT OBSERVATIONS
# ==========================================

def get_recent_observations(modality):

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT
                observation_id,
                file_path,
                confidence,
                confidence_margin,
                prediction_status,
                model_version

            FROM observations

            WHERE modality = ?
                AND model_version = '2.0'
                AND review_status != 'rejected'

            ORDER BY created_at DESC

            LIMIT ?
            """,
            (modality, MAX_SAMPLES)
        ).fetchall()

    return [dict(row) for row in rows]


# ==========================================
# STORE DRIFT REPORT
# ==========================================

def save_drift_report(report):

    report_id = report["report_id"]

    with get_connection() as connection:

        connection.execute(
            """
            INSERT INTO drift_reports (
                report_id,
                modality,
                model_version,
                sample_count,
                drift_score,
                drift_status,
                report_json,
                created_at
            )

            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report_id,
                report["modality"],
                report["model_version"],
                report["sample_count"],
                report["drift_score"],
                report["drift_status"],
                json.dumps(
                    report,
                    allow_nan=False
                ),
                report["created_at"]
            )
        )

    path = REPORTS / f"drift_{report_id}.json"

    with path.open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    return report


# ==========================================
# STATISTICAL DRIFT DETECTION
# ==========================================

def detect_data_drift(modality):

    if modality not in ["image", "audio"]:

        raise ValueError("Unsupported modality")

    initialize_database()

    observations = get_recent_observations(
        modality
    )

    report = {
        "success": True,

        "report_id": uuid4().hex,

        "modality": modality,

        "model_version": "2.0",

        "sample_count": len(observations),

        "minimum_samples": MIN_SAMPLES,

        "drift_score": None,

        "drift_status": "insufficient_data",

        "created_at": current_time()
    }

    if len(observations) < MIN_SAMPLES:

        report["recommendation"] = (
            "Collect more independent observations "
            "before estimating data drift."
        )

        report["additional_samples_required"] = (
            MIN_SAMPLES - len(observations)
        )

        return save_drift_report(report)

    reference = get_reference_features(
        modality
    )

    incoming = []

    valid_observations = []

    skipped = []

    for observation in observations:

        path = ROOT / observation["file_path"]

        try:

            features = extract_advanced_features(
                path,
                modality
            )

            if not np.all(np.isfinite(features)):

                raise ValueError("Invalid features")

            incoming.append(features)

            valid_observations.append(
                observation
            )

        except Exception:

            skipped.append(
                observation["observation_id"]
            )

    report["sample_count"] = len(incoming)

    report["skipped_samples"] = len(skipped)

    if len(incoming) < MIN_SAMPLES:

        report["recommendation"] = (
            "Insufficient valid observations."
        )

        report["additional_samples_required"] = (
            MIN_SAMPLES - len(incoming)
        )

        return save_drift_report(report)

    incoming = np.asarray(
        incoming,
        dtype=np.float32
    )

    if reference.shape[1] != incoming.shape[1]:

        raise ValueError(
            "Feature dimension mismatch"
        )

    feature_statistics = []

    for index in range(reference.shape[1]):

        result = ks_2samp(
            reference[:, index],
            incoming[:, index]
        )

        feature_statistics.append({
            "feature_index": index,
            "ks_statistic": float(
                result.statistic
            )
        })

    statistics = np.asarray([
        item["ks_statistic"]
        for item in feature_statistics
    ])

    drift_score = float(
        np.mean(statistics)
    )

    shifted_fraction = float(
        np.mean(statistics >= 0.40)
    )

    if drift_score >= 0.35:

        drift_status = "high"

        recommendation = (
            "Investigate distribution changes "
            "and collect verified labels before "
            "considering adaptive retraining."
        )

    elif drift_score >= 0.20:

        drift_status = "moderate"

        recommendation = (
            "Review recent observations and "
            "continue monitoring."
        )

    else:

        drift_status = "stable"

        recommendation = (
            "No strong distribution shift "
            "under the current heuristic."
        )

    confidences = [
        float(item["confidence"])

        for item in valid_observations
    ]

    uncertain_count = sum(

        item["prediction_status"] in [
            "unknown_candidate",
            "ambiguous"
        ]

        for item in valid_observations
    )

    feature_statistics.sort(
        key=lambda item: item["ks_statistic"],
        reverse=True
    )

    report.update({

        "reference_samples": len(reference),

        "feature_count": reference.shape[1],

        "method":
            "Mean feature-wise Kolmogorov-Smirnov statistic",

        "drift_score": round(
            drift_score, 4
        ),

        "drift_status": drift_status,

        "shifted_feature_fraction": round(
            shifted_fraction, 4
        ),

        "mean_prediction_confidence": round(
            float(np.mean(confidences)),
            4
        ),

        "uncertain_observation_rate": round(
            uncertain_count
            / len(valid_observations),
            4
        ),

        "top_shifted_features":
            feature_statistics[:10],

        "thresholds": {
            "moderate": 0.20,
            "high": 0.35
        },

        "recommendation": recommendation,

        "automatic_retraining": False,

        "test_data_used": False,

        "limitation": (
            "Distribution shift does not prove "
            "model accuracy degradation. "
            "Species composition and environmental "
            "conditions may affect the score."
        )
    })

    return save_drift_report(report)


# ==========================================
# DRIFT REPORT HISTORY
# ==========================================

def get_drift_history(modality=None):

    initialize_database()

    with get_connection() as connection:

        if modality:

            rows = connection.execute(
                """
                SELECT report_json
                FROM drift_reports

                WHERE modality = ?

                ORDER BY created_at DESC

                LIMIT 50
                """,
                (modality,)
            ).fetchall()

        else:

            rows = connection.execute(
                """
                SELECT report_json
                FROM drift_reports

                ORDER BY created_at DESC

                LIMIT 50
                """
            ).fetchall()

    return [
        json.loads(row["report_json"])
        for row in rows
    ]
