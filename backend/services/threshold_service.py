
from pathlib import Path
from datetime import datetime, timezone

import json
import joblib
import numpy as np

from sklearn.base import clone

from .custom_training_service import load_features


ROOT = Path(__file__).resolve().parents[2]

MODELS = ROOT / "backend/storage/models/v2"


# ==========================================
# CONFIDENCE AND MARGIN EXTRACTION
# ==========================================

def get_prediction_scores(model, features):

    probabilities = model.predict_proba(features)

    order = np.argsort(
        probabilities,
        axis=1
    )[:, ::-1]

    top_index = order[:, 0]

    confidence = probabilities[
        np.arange(len(features)),
        top_index
    ]

    second = probabilities[
        np.arange(len(features)),
        order[:, 1]
    ]

    margin = confidence - second

    labels = model.classes_[top_index]

    return labels, confidence, margin


# ==========================================
# SIMULATE UNFAMILIAR SPECIES
# ==========================================

def simulate_unknown_species(
    model,
    X_train,
    y_train,
    X_val,
    y_val
):

    unknown_confidence = []
    unknown_margin = []
    unknown_candidates = []

    species = [
        label
        for label in np.unique(y_train)
        if label != "environmental_noise"
    ]

    for held_out_species in species:

        train_mask = (
            y_train != held_out_species
        )

        validation_mask = (
            y_val == held_out_species
        )

        if not validation_mask.any():
            continue

        print(
            f"Simulating unknown species: "
            f"{held_out_species}",
            flush=True
        )

        temporary_model = clone(model)

        temporary_model.fit(
            X_train[train_mask],
            y_train[train_mask]
        )

        labels, confidence, margin = (
            get_prediction_scores(
                temporary_model,
                X_val[validation_mask]
            )
        )

        unknown_candidates.extend(labels)

        unknown_confidence.extend(confidence)

        unknown_margin.extend(margin)

    return (
        np.asarray(unknown_candidates),
        np.asarray(unknown_confidence),
        np.asarray(unknown_margin)
    )


# ==========================================
# EVALUATE THRESHOLD COMBINATION
# ==========================================

def evaluate_thresholds(
    actual,
    predicted,
    confidence,
    margin,
    unknown_candidates,
    unknown_confidence,
    unknown_margin,
    threshold,
    margin_threshold
):

    accepted = (
        (confidence >= threshold)
        &
        (margin >= margin_threshold)
    )

    species_mask = (
        actual != "environmental_noise"
    )

    noise_mask = (
        actual == "environmental_noise"
    )

    correct_species = (
        accepted
        &
        (predicted == actual)
        &
        species_mask
    )

    wrong_species = (
        accepted
        &
        (predicted != actual)
        &
        species_mask
        &
        (predicted != "environmental_noise")
    )

    recognition_rate = (
        correct_species.sum()
        / species_mask.sum()
    )

    wrong_acceptance_rate = (
        wrong_species.sum()
        / species_mask.sum()
    )

    unknown_accepted = (
        (unknown_confidence >= threshold)
        &
        (unknown_margin >= margin_threshold)
    )

    unknown_review_rate = float(
        np.mean(~unknown_accepted)
    )

    unknown_false_acceptance = float(
        np.mean(
            unknown_accepted
            &
            (
                unknown_candidates
                != "environmental_noise"
            )
        )
    )

    noise_rejection_rate = None

    noise_false_species_rate = None

    if noise_mask.any():

        correct_noise = (
            accepted
            &
            (
                predicted == "environmental_noise"
            )
            &
            noise_mask
        )

        false_noise_species = (
            accepted
            &
            (
                predicted != "environmental_noise"
            )
            &
            noise_mask
        )

        noise_rejection_rate = float(
            correct_noise.sum()
            / noise_mask.sum()
        )

        noise_false_species_rate = float(
            false_noise_species.sum()
            / noise_mask.sum()
        )

    score = (
        0.55 * recognition_rate
        + 0.45 * unknown_review_rate
        - 0.50 * wrong_acceptance_rate
    )

    if noise_rejection_rate is not None:

        score = (
            0.8 * score
            + 0.2 * noise_rejection_rate
            - 0.5 * noise_false_species_rate
        )

    return {
        "confidence_threshold": float(
            threshold
        ),

        "margin_threshold": float(
            margin_threshold
        ),

        "known_species_recognition_rate": float(
            recognition_rate
        ),

        "wrong_species_acceptance_rate": float(
            wrong_acceptance_rate
        ),

        "simulated_unknown_review_rate":
            unknown_review_rate,

        "simulated_unknown_false_acceptance_rate":
            unknown_false_acceptance,

        "noise_rejection_rate":
            noise_rejection_rate,

        "noise_false_species_rate":
            noise_false_species_rate,

        "optimization_score": float(score)
    }


# ==========================================
# OPTIMIZE MODEL THRESHOLDS
# ==========================================

def optimize_thresholds(modality):

    print(
        f"\nOPTIMIZING {modality.upper()} MODEL"
    )

    model = joblib.load(
        MODELS / f"{modality}_model.joblib"
    )

    X_train, y_train = load_features(
        "train",
        modality
    )

    X_val, y_val = load_features(
        "validation",
        modality
    )

    predicted, confidence, margin = (
        get_prediction_scores(
            model,
            X_val
        )
    )

    (
        unknown_candidates,
        unknown_confidence,
        unknown_margin
    ) = simulate_unknown_species(
        model,
        X_train,
        y_train,
        X_val,
        y_val
    )

    if len(unknown_confidence) == 0:

        raise ValueError(
            "No simulated unknown samples"
        )

    original_threshold = (
        0.50
        if modality == "image"
        else 0.60
    )

    baseline = evaluate_thresholds(
        y_val,
        predicted,
        confidence,
        margin,
        unknown_candidates,
        unknown_confidence,
        unknown_margin,
        original_threshold,
        0.10
    )

    candidates = []

    for threshold in np.arange(
        0.20,
        0.91,
        0.05
    ):

        for margin_threshold in [
            0.02,
            0.05,
            0.10,
            0.15,
            0.20
        ]:

            result = evaluate_thresholds(
                y_val,
                predicted,
                confidence,
                margin,
                unknown_candidates,
                unknown_confidence,
                unknown_margin,
                round(float(threshold), 2),
                margin_threshold
            )

            candidates.append(result)

    # Prefer low unfamiliar-species
    # false acceptance and low noise errors.

    eligible = [
        item for item in candidates

        if item[
            "simulated_unknown_false_acceptance_rate"
        ] <= 0.20

        and item[
            "wrong_species_acceptance_rate"
        ] <= 0.10

        and (
            item["noise_false_species_rate"] is None

            or item["noise_false_species_rate"]
            <= 0.05
        )
    ]

    pool = eligible if eligible else candidates

    best = max(
        pool,
        key=lambda item: (
            item["optimization_score"],
            item["simulated_unknown_review_rate"]
        )
    )

    report = {
        "success": True,

        "modality": modality,

        "model_version": "2.0",

        "optimization_method":
            "Validation grid search with "
            "leave-one-species-out simulation",

        "validation_samples": len(y_val),

        "simulated_unknown_samples":
            len(unknown_confidence),

        "configurations_tested":
            len(candidates),

        "constraints_satisfied":
            bool(eligible),

        "baseline_thresholds": baseline,

        "optimized_thresholds": best,

        "test_data_used": False,

        "real_unknown_validation_used": False,

        "deployment_status": "candidate",

        "optimized_at": datetime.now(
            timezone.utc
        ).isoformat()
    }

    path = (
        MODELS
        / f"{modality}_thresholds.json"
    )

    with path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    return report


def optimize_all_thresholds():

    return {
        "success": True,

        "image": optimize_thresholds("image"),

        "audio": optimize_thresholds("audio")
    }
