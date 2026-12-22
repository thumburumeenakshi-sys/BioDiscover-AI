
from pathlib import Path

import pandas as pd
import numpy as np
import librosa
import cv2

from PIL import Image


def analyze_image(file_path):
    with Image.open(file_path) as image:
        width, height = image.size
        image_format = image.format
        color_mode = image.mode

        gray = np.array(image.convert("L"))

    blur_score = float(
        cv2.Laplacian(gray, cv2.CV_64F).var()
    )

    brightness = float(np.mean(gray))

    warnings = []

    if blur_score < 100:
        warnings.append("Possible blurred image")

    if brightness < 50:
        warnings.append("Low brightness")

    if brightness > 220:
        warnings.append("Possible overexposure")

    if width < 224 or height < 224:
        warnings.append("Low image resolution")

    return {
        "type": "image",
        "width": width,
        "height": height,
        "format": image_format,
        "color_mode": color_mode,
        "blur_score": round(blur_score, 2),
        "brightness": round(brightness, 2),
        "warnings": warnings,
        "status": "Analyzed"
    }


def analyze_audio(file_path):
    audio, sample_rate = librosa.load(
        file_path,
        sr=None,
        mono=True
    )

    if len(audio) == 0:
        raise ValueError("Empty audio file")

    duration = librosa.get_duration(
        y=audio,
        sr=sample_rate
    )

    rms = float(
        np.mean(librosa.feature.rms(y=audio))
    )

    zero_crossing = float(
        np.mean(
            librosa.feature.zero_crossing_rate(audio)
        )
    )

    spectral_centroid = float(
        np.mean(
            librosa.feature.spectral_centroid(
                y=audio,
                sr=sample_rate
            )
        )
    )

    warnings = []

    if duration < 1:
        warnings.append("Very short audio recording")

    if rms < 0.005:
        warnings.append("Very low audio signal level")

    if np.max(np.abs(audio)) >= 0.99:
        warnings.append("Possible audio clipping")

    return {
        "type": "audio",
        "duration_seconds": round(duration, 2),
        "sample_rate": int(sample_rate),
        "rms_energy": round(rms, 5),
        "zero_crossing_rate": round(zero_crossing, 5),
        "spectral_centroid": round(
            spectral_centroid, 2
        ),
        "warnings": warnings,
        "status": "Analyzed"
    }


def analyze_csv(file_path):
    df = pd.read_csv(file_path)

    rows, columns = df.shape

    missing_values = int(
        df.isnull().sum().sum()
    )

    duplicates = int(
        df.duplicated().sum()
    )

    total_cells = rows * columns

    completeness = (
        100 * (1 - missing_values / total_cells)
        if total_cells else 0
    )

    preview = (
        df.head(5)
        .replace([np.inf, -np.inf], np.nan)
        .astype(object)
    )

    preview = preview.where(
        pd.notnull(preview), None
    )

    return {
        "type": "csv",
        "rows": rows,
        "columns": columns,
        "column_names": df.columns.tolist(),
        "missing_values": missing_values,
        "duplicate_rows": duplicates,
        "completeness_score": round(
            completeness, 2
        ),
        "preview": preview.to_dict(
            orient="records"
        ),
        "status": "Analyzed"
    }


def analyze_dataset(file_path):
    extension = Path(file_path).suffix.lower()

    if extension in [".jpg", ".jpeg", ".png", ".webp"]:
        return analyze_image(file_path)

    elif extension in [".wav", ".mp3", ".flac", ".ogg"]:
        return analyze_audio(file_path)

    elif extension == ".csv":
        return analyze_csv(file_path)

    else:
        raise ValueError("Unsupported file format")