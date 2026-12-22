
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from scipy.special import expit, logit

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss
)

ROOT = Path(__file__).resolve().parents[2]

PROCESSED = ROOT / "datasets/ghost_population/processed"
RESULTS = ROOT / "datasets/ghost_population/results"
MODELS = ROOT / "backend/storage/models/ghost"

RESULTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

KEYS = ["site_id", "species_id", "wave"]

# Survey reliability features

DETECTION_NUM = [
    "scheduled_minutes",
    "active_minutes",
    "uptime_ratio",
    "noise_index",
    "obstruction_index",
    "rain_index",
    "modality_suitability"
]

DETECTION_CAT = [
    "modality",
    "firmware",
    "time_of_day",
    "species_id"
]

# Ecological occupancy features

OCCUPANCY_NUM = [
    "elevation_m",
    "initial_canopy",
    "initial_isolation",
    "canopy_fraction",
    "fragmentation",
    "disturbance_index",
    "water_availability"
]

OCCUPANCY_CAT = [
    "species_id",
    "region",
    "guild",
    "wave"
]


def create_model(numeric, categorical):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="median",
            add_indicator=True
        )),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ])

    processor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical)
    ])

    return Pipeline([
        ("processor", processor),
        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=42
        ))
    ])


def build_grid(site_ids, labelled=False):

    sites = pd.read_csv(
        PROCESSED / "cleaned_sites.csv"
    )

    species = pd.read_csv(
        PROCESSED / "cleaned_species.csv"
    )

    habitat = pd.read_csv(
        PROCESSED / "cleaned_habitat_by_wave.csv"
    )

    sites = sites[
        sites["site_id"].isin(site_ids)
    ]

    waves = pd.DataFrame({
        "wave": ["W0", "W1", "W2", "W3"]
    })

    grid = sites.merge(
        species, how="cross"
    ).merge(
        waves, how="cross"
    )

    grid = grid.merge(
        habitat,
        on=["site_id", "wave"],
        how="left",
        validate="many_to_one"
    )

    if labelled:

        reference = pd.read_csv(
            PROCESSED / "cleaned_reference_occupancy.csv"
        )

        grid = grid.merge(
            reference,
            on=KEYS,
            how="left",
            validate="one_to_one"
        )

        if grid["occupied"].isna().any():
            raise ValueError("Missing CAL labels")

    return grid


def fit_models(evidence, grid):

    usable = evidence[
        evidence["observed_detection"].notna()
    ].copy()

    present = usable[
        usable["occupied"] == 1
    ]

    absent = usable[
        usable["occupied"] == 0
    ]

    # P(detection | species present)

    sensitivity_model = create_model(
        DETECTION_NUM,
        DETECTION_CAT
    )

    sensitivity_model.fit(
        present,
        present["observed_detection"].astype(int)
    )

    # P(detection | species absent)

    false_positive_model = create_model(
        DETECTION_NUM,
        DETECTION_CAT
    )

    false_positive_model.fit(
        absent,
        absent["observed_detection"].astype(int)
    )

    # Habitat-based occupancy prior

    prior_model = create_model(
        OCCUPANCY_NUM,
        OCCUPANCY_CAT
    )

    prior_model.fit(
        grid,
        grid["occupied"].astype(int)
    )

    return {
        "sensitivity": sensitivity_model,
        "false_positive": false_positive_model,
        "prior": prior_model
    }


def predict_occupancy(models, evidence, grid):

    grid = grid.copy()
    evidence = evidence.copy()

    grid["prior_probability"] = (
        models["prior"].predict_proba(grid)[:, 1]
    )

    grid["prior_probability"] = (
        grid["prior_probability"].clip(0.001, 0.999)
    )

    # Estimate sensor reliability

    evidence["detection_probability"] = (
        models["sensitivity"]
        .predict_proba(evidence)[:, 1]
    )

    evidence["false_positive_probability"] = (
        models["false_positive"]
        .predict_proba(evidence)[:, 1]
    )

    p = evidence["detection_probability"].clip(
        0.001, 0.999
    )

    q = evidence["false_positive_probability"].clip(
        0.001, 0.999
    )

    y = evidence["observed_detection"]

    # Bayesian evidence update

    evidence["log_likelihood_ratio"] = np.where(
        y.eq(1),
        np.log(p / q),
        np.log((1 - p) / (1 - q))
    )

    # Missing observations contribute no evidence

    evidence.loc[
        y.isna(),
        "log_likelihood_ratio"
    ] = 0.0

    evidence["usable"] = y.notna().astype(int)

    evidence["expected_detection_if_present"] = (
        p.where(y.notna())
    )

    evidence["expected_false_positive"] = (
        q.where(y.notna())
    )

    summary = evidence.groupby(KEYS).agg(
        survey_count=("survey_id", "size"),
        usable_surveys=("usable", "sum"),
        reported_detections=(
            "observed_detection", "sum"
        ),
        mean_detection_probability=(
            "expected_detection_if_present", "mean"
        ),
        mean_false_positive_probability=(
            "expected_false_positive", "mean"
        ),
        mean_uptime=("uptime_ratio", "mean"),
        log_evidence=("log_likelihood_ratio", "sum")
    ).reset_index()

    result = grid.merge(
        summary,
        on=KEYS,
        how="left",
        validate="one_to_one"
    )

    for col in [
        "survey_count",
        "usable_surveys",
        "reported_detections",
        "log_evidence"
    ]:
        result[col] = result[col].fillna(0)

    # Conservative evidence weighting:
    # repeated surveys may not be independent.

    evidence_weight = 0.5

    result["occupancy_probability"] = expit(
        logit(result["prior_probability"])
        + evidence_weight * result["log_evidence"]
    )

    result["raw_detection_rate"] = (
        result["reported_detections"]
        / result["usable_surveys"].replace(0, np.nan)
    )

    # Normalized predictive entropy: 0 to 1

    probability = result[
        "occupancy_probability"
    ].clip(0.000001, 0.999999)

    result["uncertainty"] = -(
        probability * np.log2(probability)
        + (1 - probability) * np.log2(1 - probability)
    )

    result["occupancy_status"] = np.select(
        [
            result["usable_surveys"].eq(0),
            probability.ge(0.8),
            probability.le(0.2)
        ],
        [
            "insufficient_evidence",
            "likely_present",
            "likely_absent"
        ],
        default="uncertain"
    )

    return result


def evaluate_predictions(result):

    y = result["occupied"].astype(int)

    p = result["occupancy_probability"]

    predicted = (p >= 0.5).astype(int)

    return {
        "accuracy": float(
            accuracy_score(y, predicted)
        ),
        "precision": float(
            precision_score(
                y, predicted, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y, predicted, zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                y, predicted, zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y, p)
        ),
        "brier_score": float(
            brier_score_loss(y, p)
        ),
        "prior_only_brier_score": float(
            brier_score_loss(
                y, result["prior_probability"]
            )
        )
    }


def train_ghost_occupancy():

    cal = pd.read_csv(
        PROCESSED / "cal_bias_features.csv"
    )

    blind = pd.read_csv(
        PROCESSED / "blind_bias_features.csv"
    )

    if "occupied" in blind.columns:
        raise ValueError("BLIND label leakage")

    cal_grid = build_grid(
        cal["site_id"].unique(),
        labelled=True
    )

    blind_grid = build_grid(
        blind["site_id"].unique(),
        labelled=False
    )

    # Five-fold validation grouped by site

    splitter = GroupKFold(n_splits=5)

    validation_results = []

    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(
            cal_grid,
            groups=cal_grid["site_id"]
        ),
        start=1
    ):

        print(f"Training validation fold {fold}/5...")

        train_grid = cal_grid.iloc[train_idx]
        val_grid = cal_grid.iloc[val_idx]

        train_evidence = cal[
            cal["site_id"].isin(train_grid["site_id"])
        ]

        val_evidence = cal[
            cal["site_id"].isin(val_grid["site_id"])
        ]

        models = fit_models(
            train_evidence,
            train_grid
        )

        predictions = predict_occupancy(
            models,
            val_evidence,
            val_grid
        )

        predictions["validation_fold"] = fold

        validation_results.append(predictions)

    validation = pd.concat(
        validation_results,
        ignore_index=True
    )

    metrics = evaluate_predictions(validation)

    validation.to_csv(
        RESULTS / "cal_validation_predictions.csv",
        index=False
    )

    print("Training final model on all CAL sites...")

    models = fit_models(cal, cal_grid)

    for name, model in models.items():

        joblib.dump(
            model,
            MODELS / f"{name}_model.joblib"
        )

    print("Predicting BLIND site occupancy...")

    predictions = predict_occupancy(
        models,
        blind,
        blind_grid
    )

    predictions.to_csv(
        RESULTS / "blind_occupancy_predictions.csv",
        index=False
    )

    report = {
        "success": True,
        "model_version": "1.0",
        "algorithm": (
            "Logistic Regression + Bayesian Evidence Fusion"
        ),
        "validation_method": "5-fold site-grouped CV",
        "cal_sites": int(cal_grid["site_id"].nunique()),
        "blind_sites": int(blind_grid["site_id"].nunique()),
        "validation_records": len(validation),
        "blind_predictions": len(predictions),
        "metrics": metrics,
        "blind_status_counts": {
            str(k): int(v)
            for k, v in predictions[
                "occupancy_status"
            ].value_counts().items()
        },
        "mean_uncertainty": float(
            predictions["uncertainty"].mean()
        ),
        "evidence_weight": 0.5,
        "blind_labels_used": False
    }

    with (
        RESULTS / "occupancy_metrics.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(report, file, indent=4)

    return report
