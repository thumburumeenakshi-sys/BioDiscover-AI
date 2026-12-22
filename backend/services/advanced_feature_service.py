
from functools import lru_cache

import numpy as np
import torch
import librosa

from PIL import Image, ImageOps

from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights
)


DEVICE = torch.device("cpu")

torch.set_num_threads(4)


# ==========================================
# PRETRAINED IMAGE FEATURE EXTRACTOR
# ==========================================

@lru_cache(maxsize=1)
def load_image_extractor():

    weights = MobileNet_V3_Small_Weights.DEFAULT

    model = mobilenet_v3_small(weights=weights)

    model.classifier = torch.nn.Identity()

    model = model.to(DEVICE)

    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    transform = weights.transforms()

    return model, transform


def extract_advanced_image_features(file_path):

    model, transform = load_image_extractor()

    with Image.open(file_path) as original:

        image = ImageOps.exif_transpose(original)

        image = image.convert("RGB")

        image = ImageOps.pad(
            image,
            (256, 256),
            color=(128, 128, 128)
        )

    tensor = transform(image)

    tensor = tensor.unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        features = model(tensor)

    features = features.cpu().numpy().flatten()

    norm = np.linalg.norm(features)

    if norm > 0:
        features = features / norm

    return features.astype(np.float32)


# ==========================================
# ADVANCED AUDIO FEATURE EXTRACTOR
# ==========================================

def extract_advanced_audio_features(file_path):

    y, sr = librosa.load(
        file_path,
        sr=22050,
        mono=True,
        duration=10
    )

    if len(y) == 0:
        raise ValueError("Empty audio file")

    if np.max(np.abs(y)) < 1e-6:
        raise ValueError("Silent audio recording")

    if len(y) < 4096:
        y = np.pad(y, (0, 4096 - len(y)))

    y = librosa.util.normalize(y)

    n_fft = 2048
    hop_length = 512

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=64
    )

    log_mel = librosa.power_to_db(
        mel,
        ref=np.max
    )

    mfcc = librosa.feature.mfcc(
        S=log_mel,
        n_mfcc=40
    )

    delta = librosa.feature.delta(
        mfcc,
        mode="nearest"
    )

    delta2 = librosa.feature.delta(
        mfcc,
        order=2,
        mode="nearest"
    )

    chroma = librosa.feature.chroma_stft(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length
    )

    contrast = librosa.feature.spectral_contrast(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length
    )

    centroid = librosa.feature.spectral_centroid(
        y=y,
        sr=sr
    )

    bandwidth = librosa.feature.spectral_bandwidth(
        y=y,
        sr=sr
    )

    rolloff = librosa.feature.spectral_rolloff(
        y=y,
        sr=sr
    )

    zcr = librosa.feature.zero_crossing_rate(y)

    rms = librosa.feature.rms(y=y)

    flatness = librosa.feature.spectral_flatness(
        y=y
    )

    feature_groups = [
        log_mel,
        mfcc,
        delta,
        delta2,
        chroma,
        contrast,
        centroid,
        bandwidth,
        rolloff,
        zcr,
        rms,
        flatness
    ]

    features = []

    for group in feature_groups:

        features.extend(np.mean(group, axis=1))
        features.extend(np.std(group, axis=1))

    features = np.asarray(
        features,
        dtype=np.float32
    )

    if not np.all(np.isfinite(features)):
        raise ValueError("Invalid audio features")

    return features


# ==========================================
# UNIFIED FEATURE EXTRACTION
# ==========================================

def extract_advanced_features(file_path, modality):

    if modality == "image":

        return extract_advanced_image_features(
            file_path
        )

    if modality == "audio":

        return extract_advanced_audio_features(
            file_path
        )

    raise ValueError(
        f"Unsupported modality: {modality}"
    )
