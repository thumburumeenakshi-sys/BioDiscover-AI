
from pathlib import Path
import hashlib
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "datasets/raw/metadata"
OUTPUT = ROOT / "datasets/splits"

OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42


def file_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            digest.update(block)

    return digest.hexdigest()


def prepare(filename, modality):

    df = pd.read_csv(META / filename)

    df["modality"] = modality

    df["sha256"] = df["file_path"].apply(
        lambda p: file_hash(ROOT / p)
    )

    # Reject identical files with conflicting labels
    conflicts = df.groupby("sha256")["species"].nunique()

    if (conflicts > 1).any():
        raise ValueError(
            f"Conflicting labels found in {filename}"
        )

    df = df.drop_duplicates("sha256").copy()

    df["label"] = df["species"]

    return df


images = prepare("image_manifest.csv", "image")
audio = prepare("audio_manifest.csv", "audio")

noise = pd.read_csv(META / "noise_manifest.csv")

noise["modality"] = "audio"
noise["label"] = "environmental_noise"

noise["sha256"] = noise["file_path"].apply(
    lambda p: file_hash(ROOT / p)
)

noise = noise.drop_duplicates("sha256").copy()

parts = []


def split_known(df, group_column):

    known = df[df["category"] == "known"].copy()
    unknown = df[df["category"] == "unknown"].copy()

    unknown["split"] = "unknown_test"

    parts.append(unknown)

    for species, group in known.groupby("species"):

        if group[group_column].nunique() < 3:
            raise ValueError(
                f"Not enough independent groups: {species}"
            )

        first = GroupShuffleSplit(
            n_splits=1,
            test_size=0.4,
            random_state=SEED
        )

        train_idx, remaining_idx = next(
            first.split(
                group,
                groups=group[group_column]
            )
        )

        train = group.iloc[train_idx].copy()
        remaining = group.iloc[remaining_idx].copy()

        second = GroupShuffleSplit(
            n_splits=1,
            test_size=0.5,
            random_state=SEED
        )

        val_idx, test_idx = next(
            second.split(
                remaining,
                groups=remaining[group_column]
            )
        )

        validation = remaining.iloc[val_idx].copy()
        test = remaining.iloc[test_idx].copy()

        train["split"] = "train"
        validation["split"] = "validation"
        test["split"] = "test"

        parts.extend([train, validation, test])


# Keep observations and recording IDs independent
split_known(images, "observation_id")
split_known(audio, "recording_id")

# Preserve original ESC-50 folds
noise["split"] = noise["fold"].map({
    1: "train",
    2: "train",
    3: "train",
    4: "validation",
    5: "test"
})

if noise["split"].isna().any():
    raise ValueError("Unexpected ESC-50 fold")

parts.append(noise)

result = pd.concat(parts, ignore_index=True)

# Detect exact duplicate content across splits
leakage = result.groupby("sha256")["split"].nunique()

if (leakage > 1).any():
    raise ValueError(
        "Duplicate content across splits detected"
    )

result.to_csv(
    OUTPUT / "master_manifest.csv",
    index=False
)

for split in [
    "train",
    "validation",
    "test",
    "unknown_test"
]:

    subset = result[result["split"] == split]

    subset.to_csv(
        OUTPUT / f"{split}.csv",
        index=False
    )

    print(f"\n{split.upper()}: {len(subset)}")
    print(subset.groupby(
        ["modality", "label"]
    ).size())

print("\nDATASET SPLITTING COMPLETED")

print("\nSplit summary:")
print(result["split"].value_counts())

print(f"\nTotal samples: {len(result)}")
print(f"Saved to: {OUTPUT}")
