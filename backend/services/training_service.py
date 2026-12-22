
from pathlib import Path
from datetime import datetime, timezone

import json
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from .feature_service import (
    extract_image_features,
    extract_audio_features
)


ROOT = Path(__file__).resolve().parents[2]

SPLITS = ROOT / "datasets/splits"
MODELS = ROOT / "backend/storage/models"

MODELS.mkdir(parents=True, exist_ok=True)


def load_features(split, modality):

    df = pd.read_csv(
        SPLITS / f"{split}.csv"
    )

    df = df[df["modality"] == modality]

    extractor = (
        extract_image_features
        if modality == "image"
        else extract_audio_features
    )

    X = []
    y = []

    total = len(df)

    for index, (_, row) in enumerate(df.iterrows()):

        path = ROOT / row["file_path"]

        print(
            f"[{split}] {modality}: "
            f"{index + 1}/{total}"
        )

        try:
            features = extractor(path)
        except Exception as error:
            raise RuntimeError(
                f"Feature extraction failed: {path}"
            ) from error

        X.append(features)
        y.append(row["label"])

    if not X:
        raise ValueError(
            f"No {modality} samples in {split}"
        )

    return np.asarray(X), np.asarray(y)


def train_model(modality):

    if modality not in ["image", "audio"]:
        raise ValueError("Invalid modality")

    print(f"\nTRAINING {modality.upper()} MODEL")

    X_train, y_train = load_features(
        "train", modality
    )

    X_val, y_val = load_features(
        "validation", modality
    )

    model = RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    labels = model.classes_.tolist()

    metrics = {
        "modality": modality,
        "algorithm": "Random Forest",
        "version": "1.0",
        "evaluation_split": "validation",
        "training_samples": len(y_train),
        "validation_samples": len(y_val),
        "feature_count": int(X_train.shape[1]),
        "classes": labels,

        "accuracy": float(
            accuracy_score(y_val, predictions)
        ),

        "precision": float(
            precision_score(
                y_val, predictions,
                average="macro",
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_val, predictions,
                average="macro",
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_val, predictions,
                average="macro",
                zero_division=0
            )
        ),

        "confusion_matrix": confusion_matrix(
            y_val,
            predictions,
            labels=labels
        ).tolist(),

        "classification_report": classification_report(
            y_val,
            predictions,
            labels=labels,
            output_dict=True,
            zero_division=0
        ),

        "trained_at": datetime.now(
            timezone.utc
        ).isoformat()
    }

    model_path = MODELS / f"{modality}_model.joblib"

    joblib.dump(model, model_path)

    metrics_path = MODELS / f"{modality}_metrics.json"

    with metrics_path.open("w") as f:
        json.dump(metrics, f, indent=4)

    print("\nTRAINING COMPLETED")
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"F1 Score: {metrics['f1_score']:.2%}")
    print(f"Model saved: {model_path}")

    return metrics
