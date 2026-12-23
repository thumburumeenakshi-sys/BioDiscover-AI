from pathlib import Path
from datetime import datetime, timezone
import json

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from .prediction_service import (
    predict_species,
    THRESHOLDS
)

from .fusion_service import fuse_predictions
from .custom_prediction_service import predict_custom_species

ROOT = Path(__file__).resolve().parents[2]

SPLITS = ROOT / "datasets/splits"

RESULTS = ROOT / "backend/storage/evaluation"

RESULTS.mkdir(parents=True, exist_ok=True)


def rate(numerator, denominator):

    return round(
        numerator / denominator, 4
    ) if denominator else None

def evaluate_samples(data, modality, version="1.0"):

    records = []

    subset = data[
        data["modality"] == modality
    ]

    for _, row in subset.iterrows():

        path = ROOT / str(row["file_path"])

        print(
            f"Evaluating {modality}: {path.name}",
            flush=True
        )
        predictor = predict_custom_species if version == "2.0" else predict_species
        prediction = predictor(path, modality)
        records.append({
            "file_path": str(row["file_path"]),
            "modality": modality,
            "actual_label": str(row["label"]),
            "candidate_species": prediction[
                "candidate_species"
            ],
            "prediction": prediction["prediction"],
            "status": prediction["status"],
            "confidence": prediction["confidence"],
            "confidence_margin": prediction[
                "confidence_margin"
            ],
            "model_version": prediction[
                "model_version"
            ]
        })

    return pd.DataFrame(records)


def evaluate_modality(modality, version="1.0"):

    if version not in {"1.0", "2.0"}:
        raise ValueError("Unsupported model version")

    output_dir = (
        RESULTS / "v2"
        if version == "2.0"
        else RESULTS
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    test = pd.read_csv(SPLITS / "test.csv")

    unknown = pd.read_csv(
        SPLITS / "unknown_test.csv"
    )

    known_results = evaluate_samples(test, modality, version)
    unknown_results = evaluate_samples(unknown, modality, version)

    if known_results.empty or unknown_results.empty:
        raise ValueError(
            f"Missing evaluation samples for {modality}"
        )

    actual = known_results["actual_label"]

    predicted = known_results["candidate_species"]

    labels = sorted(
        set(actual) | set(predicted)
    )

    species = known_results[
        known_results["actual_label"]
        != "environmental_noise"
    ]

    noise = known_results[
        known_results["actual_label"]
        == "environmental_noise"
    ]

    correct_species = (
        (species["status"] == "known_species")
        & (
            species["actual_label"]
            == species["candidate_species"]
        )
    )

    accepted_species = species[
        species["status"] == "known_species"
    ]

    unknown_detected = (
        unknown_results["status"]
        == "unknown_candidate"
    ).sum()

    unknown_review = unknown_results[
        "status"
    ].isin([
        "unknown_candidate",
        "ambiguous"
    ]).sum()

    false_known = (
        unknown_results["status"]
        == "known_species"
    ).sum()

    correct_noise = (
        noise["status"]
        == "environmental_noise"
    ).sum()

    if version == "2.0":
        model_dir = ROOT / "backend/storage/models/v2"
        metrics = json.loads((model_dir / f"{modality}_metrics.json").read_text(encoding="utf-8"))
        thresholds = json.loads((model_dir / f"{modality}_thresholds.json").read_text(encoding="utf-8"))["optimized_thresholds"]
        algorithm = metrics["algorithm"]
        confidence_threshold = thresholds["confidence_threshold"]
        margin_threshold = thresholds["margin_threshold"]
    else:
        algorithm = "Random Forest"
        confidence_threshold = THRESHOLDS[modality]
        margin_threshold = 0.10

    report = {

        "modality": modality,

        "algorithm": algorithm,

        "model_version": version,

        "evaluation_split": "test",

        "confidence_threshold": confidence_threshold,

        "margin_threshold": margin_threshold,

        "test_samples": int(len(known_results)),

        "species_samples": int(len(species)),

        "noise_samples": int(len(noise)),

        "unknown_samples": int(
            len(unknown_results)
        ),

        "accuracy": round(
            float(accuracy_score(
                actual, predicted
            )), 4
        ),

        "precision": round(
            float(precision_score(
                actual,
                predicted,
                average="macro",
                zero_division=0
            )), 4
        ),

        "recall": round(
            float(recall_score(
                actual,
                predicted,
                average="macro",
                zero_division=0
            )), 4
        ),

        "f1_score": round(
            float(f1_score(
                actual,
                predicted,
                average="macro",
                zero_division=0
            )), 4
        ),

        "species_candidate_accuracy": rate(
            int((
                species["actual_label"]
                == species["candidate_species"]
            ).sum()),
            len(species)
        ),

        "known_species_recognition_rate": rate(
            int(correct_species.sum()),
            len(species)
        ),

        "known_species_acceptance_rate": rate(
            len(accepted_species),
            len(species)
        ),

        "accepted_species_accuracy": rate(
            int(correct_species.sum()),
            len(accepted_species)
        ),

        "unknown_rejection_rate": rate(
            int(unknown_detected),
            len(unknown_results)
        ),

        "unknown_review_rate": rate(
            int(unknown_review),
            len(unknown_results)
        ),

        "unknown_false_acceptance_rate": rate(
            int(false_known),
            len(unknown_results)
        ),

        "noise_rejection_rate": rate(
            int(correct_noise),
            len(noise)
        ),

        "noise_false_species_rate": rate(
            int((
                noise["status"] == "known_species"
            ).sum()),
            len(noise)
        ),

        "unknown_misclassified_as_noise_rate": rate(
            int((unknown_results["status"] == "environmental_noise").sum()), len(unknown_results)
        ),
        "wrong_known_species_acceptance_rate": rate(
            int(((species["status"] == "known_species") & (species["actual_label"] != species["candidate_species"])).sum()), len(species)
        ),
        "classes": labels,

        "confusion_matrix": confusion_matrix(
            actual,
            predicted,
            labels=labels
        ).tolist(),

        "classification_report":
            classification_report(
                actual,
                predicted,
                labels=labels,
                output_dict=True,
                zero_division=0
            ),

        "known_status_distribution": {
            str(key): int(value)
            for key, value in known_results[
                "status"
            ].value_counts().items()
        },

        "unknown_status_distribution": {
            str(key): int(value)
            for key, value in unknown_results[
                "status"
            ].value_counts().items()
        },

        "evaluated_at": datetime.now(
            timezone.utc
        ).isoformat()
    }

    known_results.to_csv(
        output_dir / f"{modality}_test_predictions.csv",
        index=False
    )

    unknown_results.to_csv(
        output_dir / f"{modality}_unknown_predictions.csv",
        index=False
    )

    with (
        output_dir / f"{modality}_evaluation.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    return report


def evaluate_fusion(output_dir=RESULTS):

    def mock_prediction(
        species,
        status="known_species",
        confidence=0.85
    ):

        return {
            "prediction": species,
            "candidate_species": species,
            "status": status,
            "confidence": confidence
        }

    crow = mock_prediction("House Crow")

    myna = mock_prediction("Common Myna")

    noise = mock_prediction(
        "environmental_noise",
        "environmental_noise"
    )

    unknown = mock_prediction(
        "Unfamiliar biological pattern",
        "unknown_candidate",
        0.30
    )

    ambiguous = mock_prediction(
        "Ambiguous observation",
        "ambiguous",
        0.55
    )

    cases = [

        (
            "Matching species",
            crow, crow,
            "known_species"
        ),

        (
            "Conflicting species",
            crow, myna,
            "ambiguous"
        ),

        (
            "Image with audio noise",
            crow, noise,
            "known_species"
        ),

        (
            "Both unfamiliar",
            unknown, unknown,
            "unknown_candidate"
        ),

        (
            "Known and unfamiliar",
            crow, unknown,
            "ambiguous"
        ),

        (
            "Image only",
            crow, None,
            "known_species"
        ),

        (
            "Audio only",
            None, myna,
            "known_species"
        ),

        (
            "Noise only",
            None, noise,
            "environmental_noise"
        ),

        (
            "Ambiguous acoustic evidence",
            crow, ambiguous,
            "ambiguous"
        ),

        (
            "Unknown image with audio noise",
            unknown, noise,
            "unknown_candidate"
        )
    ]

    results = []

    for name, image, audio, expected in cases:

        result = fuse_predictions(
            image=image,
            audio=audio
        )

        results.append({
            "test_case": name,
            "expected": expected,
            "actual": result["status"],
            "passed": result["status"] == expected
        })

    try:

        fuse_predictions()

        empty_passed = False

    except ValueError:

        empty_passed = True

    results.append({
        "test_case": "No evidence supplied",
        "expected": "ValueError",
        "actual": (
            "ValueError"
            if empty_passed
            else "No error"
        ),
        "passed": empty_passed
    })

    passed = sum(
        item["passed"] for item in results
    )

    report = {

        "evaluation_type":
            "Simulated decision logic unit tests",

        "total_tests": len(results),

        "passed": passed,

        "failed": len(results) - passed,

        "pass_rate": rate(
            passed,
            len(results)
        ),

        "test_cases": results,

        "real_paired_dataset_used": False,

        "limitation":
            "These tests validate fusion rules, "
            "not real-world multimodal accuracy."
    }

    with (
        output_dir / "fusion_evaluation.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(report, file, indent=4)

    return report


def run_full_evaluation(version="1.0"):
    if version not in {"1.0", "2.0"}:
        raise ValueError("Unsupported model version")
    output_dir = RESULTS / "v2" if version == "2.0" else RESULTS
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "success": True,
        "model_version": version,
        "image": evaluate_modality("image", version),
        "audio": evaluate_modality("audio", version),
        "fusion": evaluate_fusion(output_dir),
        "test_data_used_for_training": False,
        "evaluation_note": "Held-out benchmark; fresh independent data is required after further tuning."
    }
    with (output_dir / "evaluation_summary.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, allow_nan=False)
    return report
