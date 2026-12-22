
from pathlib import Path
import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse


router = APIRouter(
    prefix="/api/evaluation",
    tags=["Model Evaluation"]
)

ROOT = Path(__file__).resolve().parents[2]

RESULTS = ROOT / "backend/storage/evaluation"


@router.get("/summary")
def evaluation_summary():

    path = RESULTS / "evaluation_summary.json"

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Run model evaluation first"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


@router.get("/download/{report}")
def download_report(report: str):

    allowed = {
        "image": "image_evaluation.json",
        "audio": "audio_evaluation.json",
        "fusion": "fusion_evaluation.json",
        "summary": "evaluation_summary.json",
        "image-test": "image_test_predictions.csv",
        "audio-test": "audio_test_predictions.csv",
        "image-unknown": "image_unknown_predictions.csv",
        "audio-unknown": "audio_unknown_predictions.csv"
    }

    if report not in allowed:
        raise HTTPException(
            status_code=400,
            detail="Invalid report type"
        )

    path = RESULTS / allowed[report]

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Evaluation report unavailable"
        )

    return FileResponse(
        path,
        filename=path.name,
        media_type=(
            "text/csv"
            if path.suffix == ".csv"
            else "application/json"
        )
    )
