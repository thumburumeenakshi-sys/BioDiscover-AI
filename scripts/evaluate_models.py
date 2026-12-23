import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from services.evaluation_service import run_full_evaluation

if __name__ == "__main__":
    version = sys.argv[1] if len(sys.argv) > 1 else "1.0"
    print(f"BIODISCOVER AI - MODEL EVALUATION {version}")
    report = run_full_evaluation(version)
    keys = ["modality", "model_version", "algorithm", "test_samples", "unknown_samples", "accuracy", "precision", "recall", "f1_score", "species_candidate_accuracy", "known_species_recognition_rate", "unknown_rejection_rate", "unknown_review_rate", "unknown_false_acceptance_rate", "unknown_misclassified_as_noise_rate", "wrong_known_species_acceptance_rate", "noise_rejection_rate"]
    for modality in ("image", "audio"):
        print(json.dumps({key: report[modality][key] for key in keys}, indent=4))
    print(json.dumps({key: report["fusion"][key] for key in ("total_tests", "passed", "failed", "pass_rate")}, indent=4))
    print("Reports saved in backend/storage/evaluation" + ("/v2" if version == "2.0" else ""))
