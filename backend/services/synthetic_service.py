
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import librosa
import soundfile as sf

from PIL import Image, ImageEnhance
from PIL import ImageFilter, ImageDraw


ROOT = Path(__file__).resolve().parents[2]

STORAGE = ROOT / "backend/storage/synthetic"
TRAIN_MANIFEST = ROOT / "datasets/splits/train.csv"

for folder in ["images", "audio", "metadata"]:
    (STORAGE / folder).mkdir(
        parents=True, exist_ok=True
    )


def load_training_data():

    if not TRAIN_MANIFEST.exists():
        raise FileNotFoundError(
            "Training manifest not found"
        )

    return pd.read_csv(TRAIN_MANIFEST)


# 1. SYNTHETIC IMAGE GENERATION

def generate_synthetic_images(count=10, seed=42):

    rng = np.random.default_rng(seed)

    df = load_training_data()

    images = df[
        df["modality"] == "image"
    ]

    if images.empty:
        raise ValueError("No training images")

    results = []

    effects = [
        "fog",
        "low_light",
        "blur",
        "occlusion"
    ]

    for _ in range(count):

        row = images.iloc[
            int(rng.integers(len(images)))
        ]

        source = ROOT / row["file_path"]

        with Image.open(source) as original:
            image = original.convert("RGB")

        effect = str(rng.choice(effects))

        if effect == "fog":

            fog = Image.new(
                "RGB", image.size, (220, 225, 230)
            )

            image = Image.blend(
                image, fog,
                float(rng.uniform(0.15, 0.35))
            )

        elif effect == "low_light":

            image = ImageEnhance.Brightness(
                image
            ).enhance(
                float(rng.uniform(0.4, 0.7))
            )

        elif effect == "blur":

            image = image.filter(
                ImageFilter.GaussianBlur(
                    radius=float(rng.uniform(1, 2))
                )
            )

        elif effect == "occlusion":

            width, height = image.size

            draw = ImageDraw.Draw(image)

            x = int(rng.integers(max(1, width // 2)))
            y = int(rng.integers(max(1, height // 2)))

            draw.rectangle(
                [
                    x,
                    y,
                    x + width // 6,
                    y + height // 6
                ],
                fill=(40, 65, 40)
            )

        sample_id = uuid4().hex

        output = (
            STORAGE / "images" / f"{sample_id}.png"
        )

        image.save(output)

        results.append({
            "sample_id": sample_id,
            "modality": "image",
            "label": row["label"],
            "effect": effect,
            "source_file": str(row["file_path"]),
            "source_license": str(row.get("license", "")),
            "source_url": str(row.get("source_url", "")),
            "source_attribution": str(row.get("attribution", "")),
            "file_path": str(output.relative_to(ROOT)),
            "is_synthetic": True,
            "split": "train",
            "review_required": True,
            "seed": seed
        })

    return save_manifest(results, "images")


# 2. SYNTHETIC AUDIO GENERATION

def generate_synthetic_audio(count=10, seed=42):

    rng = np.random.default_rng(seed)

    df = load_training_data()

    birds = df[
        (df["modality"] == "audio")
        & (df["label"] != "environmental_noise")
    ]

    noise = df[
        df["label"] == "environmental_noise"
    ]

    if birds.empty or noise.empty:
        raise ValueError(
            "Training audio or noise unavailable"
        )

    results = []
    sr = 22050

    for _ in range(count):

        bird = birds.iloc[
            int(rng.integers(len(birds)))
        ]

        background = noise.iloc[
            int(rng.integers(len(noise)))
        ]

        signal, _ = librosa.load(
            str(ROOT / bird["file_path"]),
            sr=sr,
            mono=True,
            duration=5
        )

        ambient, _ = librosa.load(
            str(ROOT / background["file_path"]),
            sr=sr,
            mono=True
        )

        if len(signal) == 0 or len(ambient) == 0:
            raise ValueError("Empty audio source")

        ambient = np.resize(
            ambient, len(signal)
        )

        signal_rms = np.sqrt(
            np.mean(signal ** 2)
        )

        noise_rms = np.sqrt(
            np.mean(ambient ** 2)
        )

        if signal_rms < 1e-8 or noise_rms < 1e-8:
            raise ValueError("Silent audio source")

        snr_db = float(rng.uniform(5, 20))

        scale = signal_rms / (
            noise_rms * 10 ** (snr_db / 20)
        )

        mixed = signal + ambient * scale

        peak = np.max(np.abs(mixed))

        if peak > 1:
            mixed = mixed / peak

        sample_id = uuid4().hex

        output = (
            STORAGE / "audio" / f"{sample_id}.wav"
        )

        sf.write(output, mixed, sr)

        results.append({
            "sample_id": sample_id,
            "modality": "audio",
            "label": bird["label"],
            "noise_type": background["category"],
            "snr_db": round(snr_db, 2),
            "source_file": str(bird["file_path"]),
            "noise_file": str(background["file_path"]),
            "source_license": str(bird.get("license", "")),
            "noise_license": str(background.get("license", "")),
            "source_url": str(bird.get("source_url", "")),
            "noise_source_url": str(background.get("source_url", "")),
            "recordist": str(bird.get("recordist", "")),
            "file_path": str(output.relative_to(ROOT)),
            "is_synthetic": True,
            "split": "train",
            "review_required": True,
            "seed": seed
        })

    return save_manifest(results, "audio")


# 3. SYNTHETIC ECOLOGICAL SCENARIOS

def generate_synthetic_metadata(count=10, seed=42):

    rng = np.random.default_rng(seed)

    results = []

    for _ in range(count):

        results.append({
            "sample_id": uuid4().hex,
            "modality": "metadata",
            "temperature_c": round(
                float(rng.uniform(15, 35)), 2
            ),
            "humidity_percent": round(
                float(rng.uniform(40, 95)), 2
            ),
            "rainfall_mm": round(
                float(rng.uniform(0, 50)), 2
            ),
            "habitat": str(rng.choice([
                "Forest",
                "Grassland",
                "Wetland",
                "Urban"
            ])),
            "is_synthetic": True,
            "purpose": "simulation_only",
            "seed": seed
        })

    return save_manifest(results, "metadata")


# 4. SAVE GENERATION MANIFEST

def save_manifest(results, modality):

    batch_id = uuid4().hex

    output = (
        STORAGE / modality /
        f"manifest_{batch_id}.csv"
    )

    pd.DataFrame(results).to_csv(
        output, index=False
    )

    return {
        "success": True,
        "batch_id": batch_id,
        "modality": modality,
        "generated_count": len(results),
        "manifest": str(output.relative_to(ROOT)),
        "samples": results
    }
