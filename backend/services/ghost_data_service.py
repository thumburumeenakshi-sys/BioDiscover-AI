
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "datasets/ghost_population/raw"
PROCESSED = ROOT / "datasets/ghost_population/processed"

PROCESSED.mkdir(parents=True, exist_ok=True)


def normalize_text(series):
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .replace("", pd.NA)
    )


def normalize_binary(series):

    values = normalize_text(series)

    return values.map({
        "1": 1,
        "1.0": 1,
        "true": 1,
        "yes": 1,
        "0": 0,
        "0.0": 0,
        "false": 0,
        "no": 0
    }).astype("Float64")


def clean_numeric(df, column, minimum=None, maximum=None):

    values = pd.to_numeric(
        df[column], errors="coerce"
    )

    values = values.replace(
        [np.inf, -np.inf], np.nan
    )

    if minimum is not None:
        values = values.mask(values < minimum)

    if maximum is not None:
        values = values.mask(values > maximum)

    df[column] = values


def normalize_keys(df):

    for column in [
        "survey_id",
        "site_id",
        "species_id",
        "wave"
    ]:

        if column in df.columns:

            df[column] = (
                df[column]
                .astype("string")
                .str.strip()
                .str.upper()
                .replace("", pd.NA)
            )

    return df


def check_unique(df, keys, name):

    if df[keys].isna().any().any():
        raise ValueError(
            f"Missing key in {name}: {keys}"
        )

    if df.duplicated(keys).any():

        conflicts = df[
            df.duplicated(keys, keep=False)
        ]

        conflicts.to_csv(
            PROCESSED / f"{name}_conflicts.csv",
            index=False
        )

        raise ValueError(
            f"Conflicting keys in {name}. "
            "Review conflict CSV before continuing."
        )


def clean_ghost_data():

    names = [
        "detector_outputs",
        "surveys",
        "habitat_by_wave",
        "reference_occupancy",
        "sites",
        "species"
    ]

    tables = {}
    report = {}

    # Load and normalize all datasets

    for name in names:

        df = pd.read_csv(RAW / f"{name}.csv")

        report[name] = {
            "raw_records": len(df),
            "raw_missing_cells": int(
                df.isna().sum().sum()
            ),
            "exact_duplicates": int(
                df.duplicated().sum()
            )
        }

        df = df.drop_duplicates().copy()
        df = normalize_keys(df)

        tables[name] = df

    detectors = tables["detector_outputs"]
    surveys = tables["surveys"]
    habitat = tables["habitat_by_wave"]
    reference = tables["reference_occupancy"]
    sites = tables["sites"]
    species = tables["species"]

    # 1. Detector output cleaning

    detectors["reported_detection"] = (
        normalize_binary(
            detectors["reported_detection"]
        )
    )

    clean_numeric(detectors, "model_score", 0, 1)
    clean_numeric(detectors, "event_count", 0)

    detectors["detection_missing"] = (
        detectors["reported_detection"].isna()
    )

    detectors["score_missing"] = (
        detectors["model_score"].isna()
    )

    # 2. Survey cleaning

    for column in [
        "modality",
        "firmware",
        "time_of_day"
    ]:
        surveys[column] = normalize_text(
            surveys[column]
        )

    for column in [
        "scheduled_minutes",
        "active_minutes",
        "replicate",
        "noise_index",
        "obstruction_index",
        "rain_index"
    ]:
        clean_numeric(surveys, column, 0)

    invalid_duration = (
        surveys["active_minutes"]
        > surveys["scheduled_minutes"]
    )

    surveys.loc[
        invalid_duration, "active_minutes"
    ] = np.nan

    surveys["duration_missing"] = (
        surveys["active_minutes"].isna()
    )

    surveys["uptime_ratio"] = (
        surveys["active_minutes"]
        / surveys["scheduled_minutes"].replace(0, np.nan)
    )

    surveys["uptime_ratio"] = (
        surveys["uptime_ratio"].clip(0, 1)
    )

    surveys["sensor_inactive"] = (
        surveys["active_minutes"].eq(0)
        & surveys["active_minutes"].notna()
    )

    # 3. Habitat cleaning

    clean_numeric(habitat, "canopy_fraction", 0, 1)

    for column in [
        "fragmentation",
        "disturbance_index",
        "water_availability"
    ]:
        clean_numeric(habitat, column, 0)

    # 4. Reference occupancy cleaning

    reference["occupied"] = normalize_binary(
        reference["occupied"]
    )

    if reference["occupied"].isna().any():
        raise ValueError(
            "Invalid reference occupancy labels"
        )

    # 5. Site and species cleaning

    sites["region"] = normalize_text(
        sites["region"]
    )

    species["guild"] = normalize_text(
        species["guild"]
    )

    clean_numeric(sites, "elevation_m")
    clean_numeric(sites, "initial_canopy", 0, 1)
    clean_numeric(sites, "initial_isolation", 0)
    clean_numeric(sites, "audit_cost", 0)

    for column in [
        "audio_suitability",
        "camera_suitability",
        "conservation_weight"
    ]:
        clean_numeric(species, column, 0)

    # Remove duplicates created by normalization

    for name, df in tables.items():

        tables[name] = df.drop_duplicates().copy()

    detectors = tables["detector_outputs"]
    surveys = tables["surveys"]
    habitat = tables["habitat_by_wave"]
    reference = tables["reference_occupancy"]
    sites = tables["sites"]
    species = tables["species"]

    # 6. Validate primary keys

    check_unique(
        detectors,
        ["survey_id", "species_id"],
        "detectors"
    )

    check_unique(
        surveys, ["survey_id"], "surveys"
    )

    check_unique(
        habitat, ["site_id", "wave"], "habitat"
    )

    check_unique(
        reference,
        ["site_id", "species_id", "wave"],
        "reference"
    )

    check_unique(sites, ["site_id"], "sites")
    check_unique(species, ["species_id"], "species")

    # 7. Identify CAL and BLIND sites

    cal_sites = set(reference["site_id"])

    sites["site_group"] = np.where(
        sites["site_id"].isin(cal_sites),
        "CAL",
        "BLIND"
    )

    # 8. Validate relationships

    relationships = [
        (detectors, "survey_id", surveys),
        (detectors, "species_id", species),
        (surveys, "site_id", sites),
        (habitat, "site_id", sites),
        (reference, "site_id", sites),
        (reference, "species_id", species)
    ]

    for child, key, parent in relationships:

        invalid = ~child[key].isin(parent[key])

        if invalid.any():
            raise ValueError(
                f"Unmatched {key}: {invalid.sum()} rows"
            )

    # 9. Integrate survey-level evidence

    integrated = detectors.merge(
        surveys,
        on="survey_id",
        how="left",
        validate="many_to_one"
    )

    integrated = integrated.merge(
        habitat,
        on=["site_id", "wave"],
        how="left",
        validate="many_to_one"
    )

    integrated = integrated.merge(
        sites,
        on="site_id",
        how="left",
        validate="many_to_one"
    )

    integrated = integrated.merge(
        species,
        on="species_id",
        how="left",
        validate="many_to_one"
    )

    # Preserve unavailable detections

    integrated["usable_detection"] = (
        integrated["reported_detection"].notna()
        & integrated["active_minutes"].gt(0)
    )

    integrated["observed_detection"] = (
        integrated["reported_detection"].where(
            integrated["usable_detection"]
        )
    )

    # 10. Attach CAL labels only

    integrated = integrated.merge(
        reference,
        on=["site_id", "species_id", "wave"],
        how="left",
        validate="many_to_one"
    )

    cal = integrated[
        integrated["site_group"] == "CAL"
    ].copy()

    blind = integrated[
        integrated["site_group"] == "BLIND"
    ].copy()

    if blind["occupied"].notna().any():
        raise ValueError("BLIND label leakage detected")

    if cal["occupied"].isna().any():
        raise ValueError("Missing CAL reference labels")

    blind = blind.drop(columns=["occupied"])

    # 11. Save cleaned datasets

    for name, df in tables.items():

        df.to_csv(
            PROCESSED / f"cleaned_{name}.csv",
            index=False
        )

        report[name]["cleaned_records"] = len(df)

        report[name]["remaining_missing_cells"] = int(
            df.isna().sum().sum()
        )

    cal.to_csv(
        PROCESSED / "cal_evidence.csv",
        index=False
    )

    blind.to_csv(
        PROCESSED / "blind_evidence.csv",
        index=False
    )

    summary = {
        "success": True,
        "total_raw_records": sum(
            item["raw_records"]
            for item in report.values()
        ),
        "total_cleaned_records": sum(
            item["cleaned_records"]
            for item in report.values()
        ),
        "total_sites": len(sites),
        "total_species": len(species),
        "cal_sites": int(
            sites["site_group"].eq("CAL").sum()
        ),
        "blind_sites": int(
            sites["site_group"].eq("BLIND").sum()
        ),
        "integrated_records": len(integrated),
        "cal_evidence_records": len(cal),
        "blind_evidence_records": len(blind),
        "usable_detections": int(
            integrated["usable_detection"].sum()
        ),
        "unavailable_detections": int(
            (~integrated["usable_detection"]).sum()
        ),
        "datasets": report
    }

    with (
        PROCESSED / "cleaning_report.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(summary, f, indent=4)

    return summary
