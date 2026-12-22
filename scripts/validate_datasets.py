
from pathlib import Path
import pandas as pd
from PIL import Image
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "datasets" / "raw" / "metadata"

DATASETS = {
    "Images": ("image_manifest.csv", "observation_id"),
    "Audio": ("audio_manifest.csv", "recording_id"),
    "Noise": ("noise_manifest.csv", "filename"),
    "Ecological Metadata": (
        "ecological_metadata.csv", "gbif_id"
    )
}

report = []

for name, (filename, id_column) in DATASETS.items():

    print(f"\n--- {name} ---")

    path = META / filename

    if not path.exists():
        print("Manifest missing!")
        report.append({
            "dataset": name,
            "status": "missing_manifest"
        })
        continue

    df = pd.read_csv(path)

    duplicates = int(
        df.duplicated(subset=[id_column]).sum()
    )

    missing_files = 0
    invalid_files = 0

    if "file_path" in df.columns:

        for value in df["file_path"]:

            if pd.isna(value):
                missing_files += 1
                continue

            file = ROOT / str(value)

            if not file.is_file():
                missing_files += 1
                continue

            try:
                if name == "Images":
                    with Image.open(file) as image:
                        image.load()

                elif name in {"Audio", "Noise"}:
                    info = sf.info(str(file))

                    if info.frames <= 0:
                        raise ValueError("Empty audio")

                    with sf.SoundFile(str(file)) as audio:
                        for block in audio.blocks(
                            blocksize=65536
                        ):
                            pass

            except Exception:
                invalid_files += 1
                print(f"Invalid file: {file.name}")

    missing_values = int(df.isna().sum().sum())

    print(f"Total records: {len(df)}")
    print(f"Duplicate IDs: {duplicates}")
    print(f"Missing files: {missing_files}")
    print(f"Invalid files: {invalid_files}")
    print(f"Missing values: {missing_values}")

    if "species" in df.columns:
        print("\nSpecies distribution:")
        print(df["species"].value_counts())

    if "category" in df.columns:
        print("\nCategory distribution:")
        print(df["category"].value_counts())

    report.append({
        "dataset": name,
        "total_records": len(df),
        "duplicate_ids": duplicates,
        "missing_files": missing_files,
        "invalid_files": invalid_files,
        "missing_values": missing_values,
        "status": (
            "review_required"
            if duplicates or missing_files or invalid_files
            else "basic_checks_passed"
        )
    })

output = ROOT / "datasets" / "processed"
output.mkdir(parents=True, exist_ok=True)

pd.DataFrame(report).to_csv(
    output / "validation_report.csv",
    index=False
)

print("\n==============================")
print("DATASET VALIDATION COMPLETED")
print("==============================")

print(pd.DataFrame(report).to_string(index=False))
