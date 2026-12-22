
from pathlib import Path

import json
import joblib
import numpy as np

from .advanced_feature_service import (
    extract_advanced_features
)


ROOT = Path(__file__).resolve().parents[2]

MODELS = ROOT / "backend/storage/models/v2"


def load_json(path):

    with path.open("r", encoding="utf-8") as file:

        return json.load(file)


def predict_custom_species(file_path, modality):

    if modality not in ["image", "audio"]:

        raise ValueError("Unsupported modality")

    model = joblib.load(
        MODELS / f"{modality}_model.joblib"
    )

    metrics = load_json(
        MODELS / f"{modality}_metrics.json"
    )

    threshold_report = load_json(
        MODELS / f"{modality}_thresholds.json"
    )

    configuration = threshold_report[
        "optimized_thresholds"
    ]

    threshold = configuration[
        "confidence_threshold"
    ]

    margin_threshold = configuration[
        "margin_threshold"
    ]

    constraints_satisfied = threshold_report[
        "constraints_satisfied"
    ]

    features = extract_advanced_features(
        file_path,
        modality
    ).reshape(1, -1)

    probabilities = model.predict_proba(
        features
    )[0]

    order = np.argsort(probabilities)[::-1]

    best_index = order[0]

    candidate = str(
        model.classes_[best_index]
    )

    confidence = float(
        probabilities[best_index]
    )

    margin = float(
        probabilities[order[0]]
        - probabilities[order[1]]
    )

    if confidence < threshold:

        status = "unknown_candidate"

        prediction = (
            "Unfamiliar biological pattern"
        )

    elif margin < margin_threshold:

        status = "ambiguous"

        prediction = "Ambiguous observation"

    elif candidate == "environmental_noise":

        status = "environmental_noise"

        prediction = "Environmental noise"

    else:

        status = "known_species"

        prediction = candidate

    top_predictions = [
        {
            "species": str(model.classes_[index]),

            "confidence": round(
                float(probabilities[index]),
                4
            )
        }

        for index in order[:3]
    ]

    warnings = [
        "Experimental candidate model.",
        "Independent validation is required."
    ]

    if not constraints_satisfied:

        warnings.append(
            "Unknown recognition safety "
            "constraints were not satisfied."
        )

    return {
        "success": True,

        "modality": modality,

        "prediction": prediction,

        "candidate_species": candidate,

        "status": status,

        "confidence": round(confidence, 4),

        "confidence_margin": round(margin, 4),

        "threshold": threshold,

        "margin_threshold": margin_threshold,

        "top_predictions": top_predictions,

        "model_version": "2.0",

        "algorithm": metrics["algorithm"],

        "feature_extractor": metrics[
            "feature_extractor"
        ],

        "deployment_status": "candidate",

        "constraints_satisfied":
            constraints_satisfied,

        "review_required": True,

        "warnings": warnings
    }
