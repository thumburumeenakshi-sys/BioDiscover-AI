
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets/ghost_population/raw"

files = [
    "detector_outputs.csv",
    "surveys.csv",
    "habitat_by_wave.csv",
    "reference_occupancy.csv",
    "sites.csv",
    "species.csv"
]

print("=" * 50)
print("GHOST POPULATION - DATASET INSPECTION")
print("=" * 50)

total = 0

for filename in files:

    path = RAW / filename

    if not path.exists():
        print(f"Missing file: {filename}")
        continue

    df = pd.read_csv(path)
    total += len(df)

    print(f"\n--- {filename} ---")
    print("Records:", len(df))
    print("Columns:", df.columns.tolist())
    print("Duplicates:", df.duplicated().sum())
    print("Missing values:", df.isna().sum().sum())

print("\n" + "=" * 50)
print("TOTAL RECORDS:", total)
print("INSPECTION COMPLETED")
print("=" * 50)
