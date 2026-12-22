
from pathlib import Path

import cv2
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import noisereduce as nr

from PIL import Image, ImageOps


def optimize_image(input_path, output_path):

    with Image.open(input_path) as image:

        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")

        image = ImageOps.autocontrast(image)

        image = ImageOps.pad(
            image,
            (224, 224),
            color=(0, 0, 0)
        )

        image.save(output_path)

    return {
        "type": "image",
        "resolution": "224x224",
        "color_mode": "RGB",
        "operations": [
            "Orientation correction",
            "Contrast enhancement",
            "Aspect ratio preserving resize"
        ],
        "status": "Optimized"
    }


def optimize_audio(input_path, output_path):

    audio, sr = librosa.load(
        input_path,
        sr=22050,
        mono=True
    )

    if len(audio) == 0:
        raise ValueError("Empty audio recording")

    cleaned = nr.reduce_noise(
        y=audio,
        sr=sr
    )

    normalized = librosa.util.normalize(cleaned)

    sf.write(output_path, normalized, sr)

    return {
        "type": "audio",
        "sample_rate": sr,
        "duration": round(len(normalized) / sr, 2),
        "operations": [
            "Noise reduction",
            "Resampling",
            "Amplitude normalization"
        ],
        "status": "Optimized"
    }


def optimize_csv(input_path, output_path):

    df = pd.read_csv(input_path)

    original_rows = len(df)

    df = df.drop_duplicates().copy()

    duplicates_removed = original_rows - len(df)

    missing_before = int(df.isnull().sum().sum())

    df.to_csv(output_path, index=False)

    return {
        "type": "csv",
        "original_rows": original_rows,
        "optimized_rows": len(df),
        "duplicates_removed": duplicates_removed,
        "missing_values_flagged": missing_before,
        "status": "Optimized"
    }


def optimize_dataset(input_path, output_path):

    extension = Path(input_path).suffix.lower()

    if extension in [".jpg", ".jpeg", ".png", ".webp"]:
        return optimize_image(input_path, output_path)

    elif extension in [".wav", ".mp3", ".flac", ".ogg"]:
        return optimize_audio(input_path, output_path)

    elif extension == ".csv":
        return optimize_csv(input_path, output_path)

    else:
        raise ValueError("Unsupported dataset format")
