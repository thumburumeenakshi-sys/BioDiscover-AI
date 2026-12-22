
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "datasets/raw/metadata/ecological_metadata.csv"
)

OUTPUT = ROOT / "datasets/processed"
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SOURCE)

original_count = len(df)
original_missing = int(df.isna().sum().sum())

# Remove duplicate occurrence IDs
df = df.drop_duplicates(subset=["gbif_id"]).copy()

# Validate geographical coordinates
df = df[
    df["latitude"].between(-90, 90)
    & df["longitude"].between(-180, 180)
].copy()

# Preserve information about missing fields
df["habitat_missing"] = df["habitat"].isna()
df["uncertainty_missing"] = (
    df["coordinate_uncertainty"].isna()
)

df["attribution_review_required"] = (
    df["recorded_by"].isna()
    | df["rights_holder"].isna()
)

# Handle missing descriptive fields
df["state"] = df["state"].fillna("Unknown")
df["habitat"] = df["habitat"].fillna("Not recorded")

df["recorded_by"] = (
    df["recorded_by"].fillna("Not recorded")
)

df["rights_holder"] = (
    df["rights_holder"].fillna("Not recorded")
)

# Validate observation dates
df["event_date"] = pd.to_datetime(
    df["event_date"],
    errors="coerce",
    format="mixed",
    utc=True
)

# Create seasonal features
def get_season(month):

    if pd.isna(month):
        return "Unknown"

    if month in [12, 1, 2]:
        return "Winter"

    if month in [3, 4, 5]:
        return "Pre-monsoon"

    if month in [6, 7, 8, 9]:
        return "Monsoon"

    if month in [10, 11]:
        return "Post-monsoon"

    return "Unknown"


df["season"] = df["month"].apply(get_season)

df["data_source"] = "GBIF"
df["is_synthetic"] = False

path = OUTPUT / "cleaned_ecological_metadata.csv"

df.to_csv(path, index=False)

print("\nMETADATA CLEANING COMPLETED")
print("---------------------------")

print(f"Original records: {original_count}")
print(f"Cleaned records: {len(df)}")
print(f"Removed records: {original_count - len(df)}")
print(f"Original missing cells: {original_missing}")
print(f"Remaining missing cells: {df.isna().sum().sum()}")

print("\nSeason distribution:")
print(df["season"].value_counts())

print("\nSpecies distribution:")
print(df["species"].value_counts())

print(f"\nSaved to: {path}")
