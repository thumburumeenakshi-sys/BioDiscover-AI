
import numpy as np
import cv2
import librosa

from PIL import Image, ImageOps
from skimage.feature import hog


def extract_image_features(file_path):

    with Image.open(file_path) as original:

        image = ImageOps.exif_transpose(original)
        image = image.convert("RGB")
        image = ImageOps.pad(image, (128, 128))

        image = np.asarray(image)

    gray = cv2.cvtColor(
        image, cv2.COLOR_RGB2GRAY
    )

    # Shape and texture features
    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )

    # Colour distribution features
    hsv = cv2.cvtColor(
        image, cv2.COLOR_RGB2HSV
    )

    histograms = []

    for channel, upper in [(0, 180), (1, 256), (2, 256)]:

        hist = cv2.calcHist(
            [hsv],
            [channel],
            None,
            [32],
            [0, upper]
        ).flatten()

        hist = hist / (hist.sum() + 1e-8)

        histograms.extend(hist)

    features = np.concatenate([
        hog_features,
        histograms
    ])

    return np.nan_to_num(
        features
    ).astype(np.float32)


def extract_audio_features(file_path):

    sr = 22050

    audio, _ = librosa.load(
        str(file_path),
        sr=sr,
        mono=True,
        duration=10
    )

    if len(audio) == 0:
        raise ValueError("Empty audio file")

    if np.max(np.abs(audio)) < 1e-8:
        raise ValueError("Silent audio file")

    audio = librosa.util.fix_length(
        audio,
        size=max(len(audio), 2048)
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=40
    )

    centroid = librosa.feature.spectral_centroid(
        y=audio, sr=sr
    )

    bandwidth = librosa.feature.spectral_bandwidth(
        y=audio, sr=sr
    )

    rolloff = librosa.feature.spectral_rolloff(
        y=audio, sr=sr
    )

    zcr = librosa.feature.zero_crossing_rate(
        audio
    )

    rms = librosa.feature.rms(
        y=audio
    )

    contrast = librosa.feature.spectral_contrast(
        y=audio, sr=sr
    )

    features = []

    for feature in [
        mfcc,
        centroid,
        bandwidth,
        rolloff,
        zcr,
        rms,
        contrast
    ]:

        features.extend(
            np.mean(feature, axis=1)
        )

        features.extend(
            np.std(feature, axis=1)
        )

    return np.nan_to_num(
        features
    ).astype(np.float32)
