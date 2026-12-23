import numpy as np
import librosa

def extract_image_features(file_path):
    raise ValueError('Use visual cloud service')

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
