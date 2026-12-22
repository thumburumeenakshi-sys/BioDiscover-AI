
from pathlib import Path

import librosa
import librosa.display
import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from threading import Lock

plot_lock = Lock()


def generate_spectrogram(input_path, output_path):

    audio, sr = librosa.load(
        input_path,
        sr=None,
        mono=True
    )

    if len(audio) == 0:
        raise ValueError("Empty audio file")

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=2048,
        hop_length=512,
        n_mels=128
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with plot_lock:

        fig, ax = plt.subplots(
            figsize=(12, 5)
        )

        try:
            fig.patch.set_facecolor("#0f172a")
            ax.set_facecolor("#0f172a")

            img = librosa.display.specshow(
                mel_db,
                sr=sr,
                hop_length=512,
                x_axis="time",
                y_axis="mel",
                cmap="magma",
                ax=ax
            )

            ax.set_title(
                "BioDiscover AI - Acoustic Spectrogram",
                color="white",
                fontsize=15
            )

            ax.set_xlabel("Time (seconds)", color="white")
            ax.set_ylabel("Frequency (Hz)", color="white")

            ax.tick_params(colors="white")

            colorbar = fig.colorbar(
                img,
                ax=ax,
                format="%+2.0f dB"
            )

            colorbar.ax.tick_params(colors="white")

            fig.tight_layout()

            fig.savefig(
                output_path,
                dpi=150,
                facecolor=fig.get_facecolor()
            )

        finally:
            plt.close(fig)

    return {
        "type": "mel_spectrogram",
        "sample_rate": int(sr),
        "duration_seconds": round(len(audio) / sr, 2),
        "mel_bands": 128,
        "spectrogram_file": Path(output_path).name,
        "status": "Generated"
    }
