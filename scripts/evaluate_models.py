
import sys
import json

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "backend")
)

from services.evaluation_service import (
    run_full_evaluation
)


if __name__ == "__main__":

    print("=" * 60)

    print("BIODISCOVER AI - MODEL EVALUATION")

    print("=" * 60)

    report = run_full_evaluation()

    for modality in ["image", "audio"]:

        result = report[modality]

        summary = {
            "modality": modality,
            "test_samples": result["test_samples"],
            "unknown_samples": result["unknown_samples"],
            "accuracy": result["accuracy"],
            "precision": result["precision"],
            "recall": result["recall"],
            "f1_score": result["f1_score"],
            "species_candidate_accuracy":
                result["species_candidate_accuracy"],
            "known_species_recognition_rate":
                result["known_species_recognition_rate"],
            "unknown_rejection_rate":
                result["unknown_rejection_rate"],
            "unknown_false_acceptance_rate":
                result["unknown_false_acceptance_rate"],
            "noise_rejection_rate":
                result["noise_rejection_rate"]
        }

        print(json.dumps(summary, indent=4))

    print("\nFUSION LOGIC TESTS")

    print(json.dumps({
        "total_tests": report["fusion"]["total_tests"],
        "passed": report["fusion"]["passed"],
        "failed": report["fusion"]["failed"],
        "pass_rate": report["fusion"]["pass_rate"]
    }, indent=4))

    print("\nEvaluation completed successfully.")

    print(
        "Reports saved in backend/storage/evaluation"
    )
