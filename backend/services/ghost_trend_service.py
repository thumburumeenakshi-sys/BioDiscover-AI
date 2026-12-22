
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

RESULTS = ROOT / "datasets/ghost_population/results"

WAVES = ["W0", "W1", "W2", "W3"]


def classify_trend(row):

    start = row["initial_occupancy"]
    end = row["latest_occupancy"]
    change = row["occupancy_change"]
    raw_change = row["raw_detection_change"]
    uptime_change = row["uptime_change"]
    reliability_change = row["reliability_change"]

    if (
        row["initial_usable_surveys"] < 3
        or row["latest_usable_surveys"] < 3
    ):
        return "insufficient_evidence"

    # Strong evidence of local occupancy loss

    if start >= 0.8 and end <= 0.2:
        return "probable_local_loss"

    # Raw detections declined, but occupancy
    # remains likely and monitoring quality fell.

    if (
        pd.notna(raw_change)
        and raw_change <= -0.2
        and start >= 0.7
        and end >= 0.7
        and change >= -0.15
        and (
            uptime_change <= -0.15
            or reliability_change <= -0.15
        )
    ):
        return "possible_sampling_bias"

    # Possible recovery or colonization

    if start <= 0.2 and end >= 0.8:
        return "probable_occupancy_gain"

    # Moderate ecological decline

    if change <= -0.3:
        return "possible_ecological_decline"

    # Stable presence

    if (
        start >= 0.8
        and end >= 0.8
        and abs(change) <= 0.15
    ):
        return "stable_presence"

    # Stable absence

    if (
        start <= 0.2
        and end <= 0.2
        and abs(change) <= 0.15
    ):
        return "stable_absence"

    return "uncertain_change"


def explain_trend(row):

    explanations = {
        "probable_local_loss": (
            "High initial occupancy and low latest "
            "occupancy after accounting for survey reliability."
        ),
        "possible_sampling_bias": (
            "Raw detections declined alongside monitoring "
            "quality, while corrected occupancy remains likely."
        ),
        "probable_occupancy_gain": (
            "Occupancy probability increased from "
            "likely absent to likely present."
        ),
        "possible_ecological_decline": (
            "Corrected occupancy probability decreased. "
            "Additional field evidence is required."
        ),
        "stable_presence": (
            "Species presence remains likely across endpoints."
        ),
        "stable_absence": (
            "Species absence remains likely across endpoints."
        ),
        "insufficient_evidence": (
            "Too few usable surveys for reliable trend analysis."
        ),
        "uncertain_change": (
            "Available evidence does not support "
            "a confident ecological conclusion."
        )
    }

    return explanations[row["trend_status"]]


def analyze_ghost_trends():

    df = pd.read_csv(
        RESULTS / "blind_occupancy_predictions.csv"
    )

    records = []

    for (site_id, species_id), group in df.groupby(
        ["site_id", "species_id"]
    ):

        group = group.set_index("wave").reindex(WAVES)

        if group["occupancy_probability"].isna().any():
            raise ValueError(
                f"Missing wave: {site_id}, {species_id}"
            )

        first = group.loc["W0"]
        last = group.loc["W3"]

        initial = float(first["occupancy_probability"])
        latest = float(last["occupancy_probability"])

        record = {
            "site_id": site_id,
            "species_id": species_id,
            "region": last["region"],
            "guild": last["guild"],
            "audit_cost": last["audit_cost"],
            "conservation_weight": last[
                "conservation_weight"
            ],

            "initial_occupancy": initial,
            "latest_occupancy": latest,
            "occupancy_change": latest - initial,

            "initial_detection_rate": first[
                "raw_detection_rate"
            ],
            "latest_detection_rate": last[
                "raw_detection_rate"
            ],
            "raw_detection_change": (
                last["raw_detection_rate"]
                - first["raw_detection_rate"]
            ),

            "initial_uptime": first["mean_uptime"],
            "latest_uptime": last["mean_uptime"],
            "uptime_change": (
                last["mean_uptime"]
                - first["mean_uptime"]
            ),

            "reliability_change": (
                last["mean_detection_probability"]
                - first["mean_detection_probability"]
            ),

            "canopy_change": (
                last["canopy_fraction"]
                - first["canopy_fraction"]
            ),

            "disturbance_change": (
                last["disturbance_index"]
                - first["disturbance_index"]
            ),

            "initial_usable_surveys": int(
                first["usable_surveys"]
            ),

            "latest_usable_surveys": int(
                last["usable_surveys"]
            ),

            "mean_uncertainty": float(
                group["uncertainty"].mean()
            )
        }

        for wave in WAVES:

            record[f"{wave}_occupancy"] = float(
                group.loc[wave, "occupancy_probability"]
            )

        records.append(record)

    trends = pd.DataFrame(records)

    trends["trend_status"] = trends.apply(
        classify_trend, axis=1
    )

    trends["explanation"] = trends.apply(
        explain_trend, axis=1
    )

    # Scientific investigation priority

    status_weights = {
        "probable_local_loss": 1.0,
        "possible_ecological_decline": 0.8,
        "possible_sampling_bias": 0.7,
        "insufficient_evidence": 0.7,
        "uncertain_change": 0.6,
        "probable_occupancy_gain": 0.4,
        "stable_presence": 0.1,
        "stable_absence": 0.1
    }

    trends["status_weight"] = (
        trends["trend_status"].map(status_weights)
    )

    max_weight = trends["conservation_weight"].max()

    if pd.isna(max_weight) or max_weight <= 0:
        max_weight = 1

    trends["conservation_priority"] = (
        trends["conservation_weight"]
        .div(max_weight)
        .fillna(0)
        .clip(0, 1)
    )

    trends["investigation_priority"] = (
        0.40 * trends["status_weight"]
        + 0.25 * trends["mean_uncertainty"]
        + 0.20 * trends["conservation_priority"]
        + 0.15 * trends["occupancy_change"].abs()
    ).clip(0, 1)

    trends = trends.sort_values(
        "investigation_priority",
        ascending=False
    )

    trends.to_csv(
        RESULTS / "ecological_trends.csv",
        index=False
    )

    # Species-level occupancy trends

    species_summary = df.groupby(
        ["species_id", "wave"]
    ).agg(
        mean_occupancy=(
            "occupancy_probability", "mean"
        ),
        mean_raw_detection=(
            "raw_detection_rate", "mean"
        ),
        mean_uncertainty=("uncertainty", "mean"),
        monitored_sites=("site_id", "nunique")
    ).reset_index()

    species_summary.to_csv(
        RESULTS / "species_wave_trends.csv",
        index=False
    )

    # Region-level ecological trends

    regional_summary = df.groupby(
        ["region", "wave"]
    ).agg(
        mean_occupancy=(
            "occupancy_probability", "mean"
        ),
        mean_raw_detection=(
            "raw_detection_rate", "mean"
        ),
        mean_uncertainty=("uncertainty", "mean"),
        mean_uptime=("mean_uptime", "mean")
    ).reset_index()

    regional_summary.to_csv(
        RESULTS / "regional_wave_trends.csv",
        index=False
    )

    report = {
        "success": True,
        "total_site_species_pairs": len(trends),
        "sites_analyzed": int(
            trends["site_id"].nunique()
        ),
        "species_analyzed": int(
            trends["species_id"].nunique()
        ),
        "regions_analyzed": int(
            trends["region"].nunique()
        ),
        "trend_counts": {
            str(k): int(v)
            for k, v in trends[
                "trend_status"
            ].value_counts().items()
        },
        "high_priority_cases": int(
            trends["investigation_priority"]
            .ge(0.7).sum()
        ),
        "mean_investigation_priority": float(
            trends["investigation_priority"].mean()
        )
    }

    with (
        RESULTS / "ecological_trend_report.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(report, file, indent=4)

    return report
