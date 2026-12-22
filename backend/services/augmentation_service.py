
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from PIL import Image, ImageOps, ImageEnhance


def augment_image(input_path, output_folder):

    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    with Image.open(input_path) as source:
        image = ImageOps.exif_transpose(source)
        image = image.convert("RGB")

    variations = {
        "flipped": ImageOps.mirror(image),

        "rotated": image.rotate(
            15,
            fillcolor=(0, 0, 0)
        ),

        "bright": ImageEnhance.Brightness(
            image
        ).enhance(1.2),

        "dark": ImageEnhance.Brightness(
            image
        ).enhance(0.8),

        "contrast": ImageEnhance.Contrast(
            image
        ).enhance(1.2)
    }

    generated_files = []

    for name, augmented in variations.items():

        output_path = (
            output_folder / f"{name}.png"
        )

        augmented.save(output_path)
        generated_files.append(output_path.name)

    return {
        "type": "image",
        "generated_count": len(generated_files),
        "generated_files": generated_files,
        "status": "Augmented"
    }


def augment_audio(input_path, output_folder):

    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    audio, sr = librosa.load(
        input_path,
        sr=None,
        mono=True
    )

    if len(audio) == 0:
        raise ValueError("Empty audio recording")

    rng = np.random.default_rng(42)

    noise = rng.normal(
        0, 0.001, len(audio)
    )

    variations = {
        "pitch_up": librosa.effects.pitch_shift(
            audio,
            sr=sr,
            n_steps=1
        ),

        "pitch_down": librosa.effects.pitch_shift(
            audio,
            sr=sr,
            n_steps=-1
        ),

        "slow": librosa.effects.time_stretch(
            audio,
            rate=0.9
        ),

        "fast": librosa.effects.time_stretch(
            audio,
            rate=1.1
        ),

        "noise_added": audio + noise
    }

    generated_files = []

    for name, augmented in variations.items():

        output_path = (
            output_folder / f"{name}.wav"
        )

        augmented = np.clip(
            augmented, -1.0, 1.0
        )

        sf.write(output_path, augmented, sr)

        generated_files.append(output_path.name)

    return {
        "type": "audio",
        "generated_count": len(generated_files),
        "generated_files": generated_files,
        "status": "Augmented"
    }


def augment_dataset(input_path, output_folder):

    extension = Path(input_path).suffix.lower()

    if extension in [
        ".jpg", ".jpeg", ".png", ".webp"
    ]:
        return augment_image(
            input_path, output_folder
        )

    elif extension in [
        ".wav", ".mp3", ".flac", ".ogg"
    ]:
        return augment_audio(
            input_path, output_folder
        )

    else:
        raise ValueError(
            "Augmentation supports images and audio"
        )
