
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from backend.services.training_service import train_model


if __name__ == "__main__":

    image_metrics = train_model("image")

    audio_metrics = train_model("audio")

    print("\n============================")
    print("ALL AI MODELS TRAINED")
    print("============================")

    print(
        f"Image accuracy: "
        f"{image_metrics['accuracy']:.2%}"
    )

    print(
        f"Audio accuracy: "
        f"{audio_metrics['accuracy']:.2%}"
    )
