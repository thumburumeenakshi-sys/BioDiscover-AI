
from pathlib import Path
import json

from fastapi import APIRouter, HTTPException

router = APIRouter(
    prefix="/api/models",
    tags=["AI Models"]
)

MODELS = (
    Path(__file__).resolve().parents[1]
    / "storage/models"
)


@router.get("/metrics")
def get_model_metrics():

    results = []

    for modality in ["image", "audio"]:

        path = MODELS / f"{modality}_metrics.json"

        if path.exists():

            with path.open("r") as f:
                results.append(json.load(f))

    return {
        "trained_models": len(results),
        "models": results
    }
