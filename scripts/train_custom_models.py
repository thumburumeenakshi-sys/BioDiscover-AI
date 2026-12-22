
from pathlib import Path
import sys
import json


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "backend")
)


from services.custom_training_service import (
    train_all_custom_models
)


if __name__ == "__main__":

    print("=" * 60)

    print("BIODISCOVER AI - CUSTOM MODEL TRAINING V2.0")

    print("=" * 60)

    results = train_all_custom_models()

    for modality in ["image", "audio"]:

        report = results[modality]

        summary = {
            "modality": modality,

            "model_version": report["model_version"],

            "algorithm": report["algorithm"],

            "feature_extractor": report[
                "feature_extractor"
            ],

            "training_samples": report[
                "training_samples"
            ],

            "validation_samples": report[
                "validation_samples"
            ],

            "feature_count": report["feature_count"],

            "candidate_count": report["candidate_count"],

            "accuracy": report["accuracy"],

            "precision": report["precision"],

            "recall": report["recall"],

            "f1_score": report["f1_score"],

            "species_accuracy": report[
                "species_accuracy"
            ],

            "deployment_status": report[
                "deployment_status"
            ]
        }

        print(f"\n{modality.upper()} MODEL SUMMARY")

        print(json.dumps(summary, indent=4))

    print("\nCustom model training completed.")

    print("Models saved in backend/storage/models/v2")

    print("Version 1.0 models preserved.")
