
from pathlib import Path
import json
import pandas as pd

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

router = APIRouter(
    prefix="/api/ghost",
    tags=["Ghost Population"]
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "datasets/ghost_population/results"


def read_json(filename):

    path = RESULTS / filename

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Result not found: {filename}"
        )

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def read_csv(filename):

    path = RESULTS / filename

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Result not found: {filename}"
        )

    df = pd.read_csv(path)

    return json.loads(
        df.to_json(orient="records")
    )


@router.get("/dashboard")
def get_dashboard():

    return {
        "occupancy": read_json(
            "occupancy_metrics.json"
        ),
        "ecology": read_json(
            "ecological_trend_report.json"
        ),
        "audit": read_json(
            "field_verification_report.json"
        )
    }


@router.get("/occupancy")
def get_occupancy():

    return read_csv(
        "blind_occupancy_predictions.csv"
    )


@router.get("/trends")
def get_trends():

    return read_csv(
        "ecological_trends.csv"
    )


@router.get("/species-trends")
def get_species_trends():

    return read_csv(
        "species_wave_trends.csv"
    )


@router.get("/regional-trends")
def get_regional_trends():

    return read_csv(
        "regional_wave_trends.csv"
    )


@router.get("/audit-plan")
def get_audit_plan():

    return read_csv(
        "field_verification_plan.csv"
    )


@router.get("/audit-cases")
def get_audit_cases():

    return read_csv(
        "field_verification_cases.csv"
    )


@router.get("/download/{report}")
def download_report(report: str):

    allowed = {
        "occupancy": "blind_occupancy_predictions.csv",
        "trends": "ecological_trends.csv",
        "audit": "field_verification_plan.csv",
        "audit-cases": "field_verification_cases.csv"
    }

    if report not in allowed:
        raise HTTPException(
            status_code=404,
            detail="Invalid report"
        )

    filename = allowed[report]
    path = RESULTS / filename

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Report unavailable"
        )

    return FileResponse(
        path,
        media_type="text/csv",
        filename=filename
    )
