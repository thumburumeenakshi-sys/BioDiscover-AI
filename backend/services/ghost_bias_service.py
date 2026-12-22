
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "datasets/ghost_population/processed"


def build_bias_features(df):

    df = df.copy()

    numeric_columns = [
        "scheduled_minutes",
        "active_minutes",
        "noise_index",
        "obstruction_index",
        "rain_index",
        "uptime_ratio",
        "audio_suitability",
        "camera_suitability",
        "model_score",
        "event_count",
        "canopy_fraction",
        "fragmentation",
        "disturbance_index",
        "water_availability"
    ]

    for col in numeric_columns:

        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

        df[col + "_missing"] = (
            df[col].isna().astype(int)
        )

    # Effective monitoring effort

    df["log_active_minutes"] = np.log1p(
        df["active_minutes"].clip(lower=0)
    )

    df["lost_monitoring_minutes"] = (
        df["scheduled_minutes"]
        - df["active_minutes"]
    ).clip(lower=0)

    # Environmental interference

    df["environmental_interference"] = (
        df[
            [
                "noise_index",
                "obstruction_index",
                "rain_index"
            ]
        ].mean(axis=1, skipna=False)
    )

    # Modality-specific suitability

    modality = (
        df["modality"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    df["modality_suitability"] = np.nan

    audio_mask = modality.eq("audio").fillna(False)
    camera_mask = modality.eq("camera").fillna(False)

    df.loc[
        audio_mask, "modality_suitability"
    ] = df.loc[audio_mask, "audio_suitability"]

    df.loc[
        camera_mask, "modality_suitability"
    ] = df.loc[camera_mask, "camera_suitability"]

    # Detection availability

    df["detection_available"] = (
        df["observed_detection"].notna().astype(int)
    )

    # Events per active minute

    df["event_rate"] = (
        df["event_count"]
        / df["active_minutes"].where(
            df["active_minutes"] > 0
        )
    )

    # Habitat pressure indicator

    df["habitat_pressure"] = (
        df["fragmentation"]
        + df["disturbance_index"]
        + (1 - df["canopy_fraction"])
    ) / 3

    return df


def prepare_bias_datasets():

    cal = pd.read_csv(
        PROCESSED / "cal_evidence.csv"
    )

    blind = pd.read_csv(
        PROCESSED / "blind_evidence.csv"
    )

    cal = build_bias_features(cal)
    blind = build_bias_features(blind)

    cal.to_csv(
        PROCESSED / "cal_bias_features.csv",
        index=False
    )

    blind.to_csv(
        PROCESSED / "blind_bias_features.csv",
        index=False
    )

    return {
        "cal_records": len(cal),
        "blind_records": len(blind),
        "cal_sites": cal["site_id"].nunique(),
        "blind_sites": blind["site_id"].nunique(),
        "modalities": cal["modality"].unique().tolist(),
        "cal_usable_detections": int(
            cal["detection_available"].sum()
        ),
        "blind_usable_detections": int(
            blind["detection_available"].sum()
        ),
        "total_features": len(cal.columns),
        "blind_label_leakage": (
            "occupied" in blind.columns
        )
    }
