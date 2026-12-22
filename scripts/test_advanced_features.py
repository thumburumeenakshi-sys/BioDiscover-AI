
from pathlib import Path
import sys

import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "backend"))

from services.advanced_feature_service import (
    extract_advanced_features
)


train = pd.read_csv(
    ROOT / "datasets/splits/train.csv"
)


print("=" * 50)
print("BIODISCOVER AI - ADVANCED FEATURE TEST")
print("=" * 50)


for modality in ["image", "audio"]:

    subset = train[
        (train["modality"] == modality) &
        (train["label"] != "environmental_noise")
    ]

    row = subset.iloc[0]

    path = ROOT / str(row["file_path"])

    features = extract_advanced_features(
        path,
        modality
    )

    print(f"\nModality: {modality}")
    print(f"Species: {row['label']}")
    print(f"File: {path.name}")
    print(f"Feature count: {len(features)}")
    print(f"Feature shape: {features.shape}")
    print(f"Data type: {features.dtype}")
    print(f"All finite: {np.isfinite(features).all()}")
    print(f"Feature extraction: SUCCESS")


print("\nAdvanced feature testing completed.")
