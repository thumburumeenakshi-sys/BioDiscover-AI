
from pathlib import Path
import joblib
import numpy as np

from .feature_service import (
    extract_image_features,
    extract_audio_features
)

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "backend/storage/models"

# Preliminary thresholds
THRESHOLDS = {
    "image": 0.50,
    "audio": 0.60
}


def predict_species(file_path, modality):

    if modality not in THRESHOLDS:
        raise ValueError("Unsupported modality")

    model_path = MODELS / f"{modality}_model.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            "Model has not been trained"
        )

    model = joblib.load(model_path)

    extractor = (
        extract_image_features
        if modality == "image"
        else extract_audio_features
    )

    features = extractor(file_path)

    probabilities = model.predict_proba(
        features.reshape(1, -1)
    )[0]

    classes = model.classes_

    order = np.argsort(probabilities)[::-1]

    best_index = int(order[0])

    predicted_label = str(classes[best_index])

    confidence = float(
        probabilities[best_index]
    )

    threshold = THRESHOLDS[modality]

    margin = float(
        probabilities[order[0]]
        - probabilities[order[1]]
    ) if len(order) > 1 else 1.0

    if confidence < threshold:

        status = "unknown_candidate"
        final_label = "Unfamiliar biological pattern"

    elif margin < 0.10:

        status = "ambiguous"
        final_label = "Ambiguous observation"

    elif predicted_label == "environmental_noise":

        status = "environmental_noise"
        final_label = "Environmental noise"

    else:

        status = "known_species"
        final_label = predicted_label

    top_predictions = [
        {
            "species": str(classes[i]),
            "confidence": round(
                float(probabilities[i]), 4
            )
        }
        for i in order[:3]
    ]

    return {
        "success": True,
        "modality": modality,
        "prediction": final_label,
        "candidate_species": predicted_label,
        "confidence": round(confidence, 4),
        "confidence_margin": round(margin, 4),
        "threshold": threshold,
        "status": status,
        "top_predictions": top_predictions,
        "model_version": "1.0",
        "algorithm": "Random Forest",
        "review_required": status in [
            "unknown_candidate",
            "ambiguous"
        ]
    }
