
from pathlib import Path
import shutil
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw"

ESC = RAW / "noise" / "ESC-50"
OUTPUT = RAW / "noise" / "selected"

METADATA = ESC / "meta" / "esc50.csv"
MANIFEST = RAW / "metadata" / "noise_manifest.csv"

CATEGORIES = [
    "rain",
    "wind",
    "thunderstorm",
    "sea_waves",
    "engine"
]

if not METADATA.exists():
    raise FileNotFoundError(
        "ESC-50 metadata not found"
    )

df = pd.read_csv(METADATA)

selected = df[
    df["category"].isin(CATEGORIES)
]

records = []

for _, row in selected.iterrows():

    category = row["category"]

    folder = OUTPUT / category
    folder.mkdir(parents=True, exist_ok=True)

    source = ESC / "audio" / row["filename"]
    destination = folder / row["filename"]

    if not source.exists():
        print(f"Missing: {source.name}")
        continue

    shutil.copy2(source, destination)

    records.append({
        "filename": row["filename"],
        "category": category,
        "label": "environmental_noise",
        "source": "ESC-50",
        "source_id": row["src_file"],
        "fold": row["fold"],
        "license": "CC BY-NC 3.0",
        "source_url": (
            "https://github.com/karolpiczak/ESC-50"
        ),
        "file_path": str(
            destination.relative_to(ROOT)
        )
    })

MANIFEST.parent.mkdir(
    parents=True, exist_ok=True
)

result = pd.DataFrame(records)
result.to_csv(MANIFEST, index=False)

print("\nNoise collection completed!")

if not result.empty:
    print(result.groupby("category").size())

print(f"\nTotal noise recordings: {len(result)}")
print(f"Manifest saved: {MANIFEST}")
