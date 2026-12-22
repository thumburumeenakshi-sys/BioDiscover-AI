
from pathlib import Path
from datetime import datetime, timezone

import json
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from .advanced_feature_service import (
    extract_advanced_features
)


ROOT = Path(__file__).resolve().parents[2]

SPLITS = ROOT / "datasets/splits"

MODELS = ROOT / "backend/storage/models/v2"

MODELS.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD TRAINING AND VALIDATION FEATURES
# ==========================================

def load_features(split, modality):

    data = pd.read_csv(
        SPLITS / f"{split}.csv"
    )

    data = data[
        data["modality"] == modality
    ]

    if data.empty:
        raise ValueError(
            f"No {modality} samples in {split}"
        )

    X = []
    y = []

    total = len(data)

    for index, (_, row) in enumerate(
        data.iterrows(), start=1
    ):

        path = ROOT / str(row["file_path"])

        print(
            f"[{split}] [{modality}] "
            f"{index}/{total}: {path.name}",
            flush=True
        )

        features = extract_advanced_features(
            path,
            modality
        )

        X.append(features)
        y.append(str(row["label"]))

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y)
    )


# ==========================================
# CUSTOM CLASSIFIER CONFIGURATIONS
# ==========================================

def build_candidates():

    candidates = []

    for trees in [100, 200]:

        candidates.append((
            f"Random Forest - {trees} trees",

            RandomForestClassifier(
                n_estimators=trees,
                class_weight="balanced",
                random_state=42,
                n_jobs=2
            ),

            {
                "n_estimators": trees,
                "class_weight": "balanced"
            }
        ))

    for c in [0.1, 1.0, 10.0]:

        candidates.append((
            f"SVM - C={c}",

            Pipeline([
                ("scaler", StandardScaler()),

                ("classifier", SVC(
                    C=c,
                    kernel="rbf",
                    probability=True,
                    class_weight="balanced",
                    random_state=42
                ))
            ]),

            {
                "C": c,
                "kernel": "rbf",
                "class_weight": "balanced"
            }
        ))

    for c in [0.1, 1.0, 10.0]:

        candidates.append((
            f"Logistic Regression - C={c}",

            Pipeline([
                ("scaler", StandardScaler()),

                ("classifier", LogisticRegression(
                    C=c,
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42
                ))
            ]),

            {
                "C": c,
                "class_weight": "balanced"
            }
        ))

    return candidates


# ==========================================
# EVALUATE A CLASSIFIER
# ==========================================

def calculate_metrics(actual, predicted):

    species_mask = (
        actual != "environmental_noise"
    )

    species_accuracy = (
        float(accuracy_score(
            actual[species_mask],
            predicted[species_mask]
        ))
        if species_mask.any()
        else None
    )

    return {
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),

        "precision": float(
            precision_score(
                actual,
                predicted,
                average="macro",
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                actual,
                predicted,
                average="macro",
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                actual,
                predicted,
                average="macro",
                zero_division=0
            )
        ),

        "species_accuracy": species_accuracy
    }


# ==========================================
# TRAIN CUSTOM MODEL
# ==========================================

def train_custom_model(modality):

    if modality not in ["image", "audio"]:

        raise ValueError(
            "Unsupported modality"
        )

    print(
        f"\nTRAINING CUSTOM {modality.upper()} MODEL"
    )

    X_train, y_train = load_features(
        "train",
        modality
    )

    X_val, y_val = load_features(
        "validation",
        modality
    )

    results = []

    best_model = None
    best_result = None
    best_score = -1.0

    for name, model, parameters in build_candidates():

        print(
            f"\nTraining: {name}",
            flush=True
        )

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_val)

        predictions = model.classes_[
            np.argmax(probabilities, axis=1)
        ]

        metrics = calculate_metrics(
            y_val,
            predictions
        )

        # Give species performance additional
        # importance to reduce noise-class bias.

        score = (
            0.5 * metrics["f1_score"]
            + 0.5 * metrics["species_accuracy"]
        )

        result = {
            "algorithm": name,
            "parameters": parameters,
            **metrics,
            "selection_score": float(score)
        }

        results.append(result)

        print(
            f"Accuracy: {metrics['accuracy']:.2%}"
        )

        print(
            f"Species accuracy: "
            f"{metrics['species_accuracy']:.2%}"
        )

        print(
            f"F1-score: {metrics['f1_score']:.2%}"
        )

        if score > best_score:

            best_score = score
            best_model = model
            best_result = result

    probabilities = best_model.predict_proba(X_val)

    predictions = best_model.classes_[
        np.argmax(probabilities, axis=1)
    ]

    classes = best_model.classes_.tolist()

    # Save the selected candidate model.
    # Version 1.0 remains untouched.

    model_path = MODELS / f"{modality}_model.joblib"

    joblib.dump(best_model, model_path)

    results.sort(
        key=lambda item: item["selection_score"],
        reverse=True
    )

    report = {
        "success": True,

        "modality": modality,

        "model_version": "2.0",

        "deployment_status": "candidate",

        "feature_extractor": (
            "MobileNetV3 Small"
            if modality == "image"
            else "Advanced Acoustic Features"
        ),

        "algorithm": best_result["algorithm"],

        "best_parameters": best_result["parameters"],

        "accuracy": best_result["accuracy"],

        "precision": best_result["precision"],

        "recall": best_result["recall"],

        "f1_score": best_result["f1_score"],

        "species_accuracy": best_result[
            "species_accuracy"
        ],

        "selection_score": best_score,

        "training_samples": len(y_train),

        "validation_samples": len(y_val),

        "feature_count": int(X_train.shape[1]),

        "classes": classes,

        "candidate_count": len(results),

        "algorithm_comparison": results,

        "confusion_matrix": confusion_matrix(
            y_val,
            predictions,
            labels=classes
        ).tolist(),

        "classification_report": classification_report(
            y_val,
            predictions,
            labels=classes,
            output_dict=True,
            zero_division=0
        ),

        "evaluation_split": "validation",

        "test_data_used": False,

        "synthetic_data_used": False,

        "confidence_threshold_optimized": False,

        "trained_at": datetime.now(
            timezone.utc
        ).isoformat()
    }

    report_path = (
        MODELS / f"{modality}_metrics.json"
    )

    with report_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print(f"\nBEST MODEL: {best_result['algorithm']}")

    print(f"Model saved: {model_path}")

    return report


def train_all_custom_models():

    image = train_custom_model("image")

    audio = train_custom_model("audio")

    return {
        "success": True,
        "image": image,
        "audio": audio
    }
