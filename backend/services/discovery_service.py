
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

from .feature_service import (
    extract_image_features,
    extract_audio_features
)

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "datasets/splits"


def discover_patterns(modality):

    if modality not in ["image", "audio"]:
        raise ValueError("Unsupported modality")

    df = pd.read_csv(
        SPLITS / "unknown_test.csv"
    )

    df = df[
        df["modality"] == modality
    ].reset_index(drop=True)

    if len(df) < 3:
        raise ValueError("Insufficient observations")

    extractor = (
        extract_image_features
        if modality == "image"
        else extract_audio_features
    )

    features = []

    for _, row in df.iterrows():

        path = ROOT / row["file_path"]

        features.append(
            extractor(path)
        )

    X = np.asarray(features)

    X = StandardScaler().fit_transform(X)

    # Reduce feature dimensions
    components = min(
        5, len(X) - 1, X.shape[1]
    )

    embeddings = PCA(
        n_components=components,
        random_state=42
    ).fit_transform(X)

    embeddings = StandardScaler().fit_transform(
        embeddings
    )

    # Unsupervised clustering
    clustering = DBSCAN(
        eps=2.0,
        min_samples=3
    )

    labels = clustering.fit_predict(
        embeddings
    )

    # Two-dimensional visualization
    coordinates = PCA(
        n_components=2,
        random_state=42
    ).fit_transform(embeddings)

    cluster_ids = sorted(
        int(label)
        for label in set(labels)
        if label != -1
    )

    clusters = []

    for cluster_id in cluster_ids:

        count = int(
            np.sum(labels == cluster_id)
        )

        clusters.append({
            "cluster_id": cluster_id,
            "sample_count": count,
            "status": "investigation_required"
        })

    observations = []

    for index, row in df.iterrows():

        cluster_id = int(labels[index])

        observations.append({
            "observation_id": index + 1,
            "filename": Path(
                row["file_path"]
            ).name,
            "cluster_id": cluster_id,
            "x": round(
                float(coordinates[index][0]), 4
            ),
            "y": round(
                float(coordinates[index][1]), 4
            ),
            "status": (
                "unclustered"
                if cluster_id == -1
                else "clustered"
            )
        })

    valid = labels != -1

    silhouette = None

    if 2 <= len(cluster_ids) < int(valid.sum()):

        silhouette = round(
            float(silhouette_score(
                embeddings[valid],
                labels[valid]
            )), 4
        )

    return {
        "success": True,
        "modality": modality,
        "algorithm": "PCA + DBSCAN",
        "total_observations": len(df),
        "total_clusters": len(cluster_ids),
        "unclustered_observations": int(
            np.sum(labels == -1)
        ),
        "silhouette_score": silhouette,
        "clusters": clusters,
        "observations": observations,
        "dataset": "held_out_unknown_pilot",
        "scientific_review_required": True
    }
