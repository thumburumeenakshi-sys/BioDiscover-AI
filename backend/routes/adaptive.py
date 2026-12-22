
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    HTTPException
)

from pydantic import BaseModel, Field

from starlette.concurrency import (
    run_in_threadpool
)

from services.adaptive_feedback_service import (
    register_observation,
    submit_feedback,
    get_review_queue,
    get_adaptive_summary,
    KNOWN_SPECIES,
    SPECIAL_LABELS,
    FORMATS
)
from services.adaptive_drift_service import (
    detect_data_drift,
    get_drift_history
)
from services.adaptive_training_service import (
    retrain_model,
    get_training_history,
    get_model_registry
)
from fastapi.responses import FileResponse

from services.adaptive_database import (
    ROOT,
    OBSERVATIONS,
    get_connection
)

router = APIRouter(
    prefix="/api/adaptive",
    tags=["Adaptive AI Engine"]
)


class FeedbackRequest(BaseModel):

    observation_id: str

    decision: Literal[
        "verified",
        "rejected"
    ]

    reviewer: str = Field(
        min_length=1,
        max_length=100
    )

    verified_label: str | None = None

    notes: str = Field(
        default="",
        max_length=2000
    )


@router.get("/summary")
def adaptive_summary():

    return get_adaptive_summary()


@router.get("/queue")
def review_queue(limit: int = 100):

    observations = get_review_queue(limit)

    return {
        "success": True,
        "count": len(observations),
        "observations": observations
    }


@router.get("/labels")
def available_labels():

    return {
        "known_species": KNOWN_SPECIES,
        "special_labels": SPECIAL_LABELS
    }


@router.post("/observe")
async def observe(
    file: UploadFile = File(...)
):

    try:

        suffix = Path(
            file.filename or ""
        ).suffix.lower()

        if suffix not in FORMATS:

            raise HTTPException(
                status_code=400,
                detail="Unsupported file format"
            )

        with TemporaryDirectory() as directory:

            path = (
                Path(directory)
                / f"observation{suffix}"
            )

            size = 0

            with path.open("wb") as output:

                while True:

                    chunk = await file.read(
                        1024 * 1024
                    )

                    if not chunk:
                        break

                    size += len(chunk)

                    if size > 50 * 1024 * 1024:

                        raise HTTPException(
                            status_code=413,
                            detail="File exceeds 50 MB"
                        )

                    output.write(chunk)

            return await run_in_threadpool(
                register_observation,
                path,
                file.filename
            )

    except HTTPException:

        raise

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=422,
            detail=f"Observation failed: {error}"
        )

    finally:

        await file.close()


@router.post("/feedback")
def feedback(request: FeedbackRequest):

    try:

        return submit_feedback(
            observation_id=request.observation_id,
            decision=request.decision,
            reviewer=request.reviewer,
            verified_label=request.verified_label,
            notes=request.notes
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

@router.post("/drift/{modality}")
def analyze_drift(modality: Literal["image", "audio"]):

    try:

        return detect_data_drift(modality)

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=422,
            detail=f"Drift analysis failed: {error}"
        )


@router.get("/drift-history")
def drift_history(
    modality: Literal["image", "audio"] | None = None
):

    reports = get_drift_history(modality)

    return {
        "success": True,
        "count": len(reports),
        "reports": reports
    }

@router.post("/retrain/{modality}")
def adaptive_retrain(
    modality: Literal["image", "audio"]
):

    try:

        return retrain_model(modality)

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=422,
            detail=f"Retraining failed: {error}"
        )


@router.get("/training-history")
def training_history():

    runs = get_training_history()

    return {
        "success": True,
        "count": len(runs),
        "runs": runs
    }


@router.get("/model-registry")
def model_registry():

    models = get_model_registry()

    return {
        "success": True,
        "count": len(models),
        "models": models
    }
@router.get("/observation/{observation_id}/media")
def observation_media(observation_id: str):

    with get_connection() as connection:

        row = connection.execute(
            """
            SELECT file_path
            FROM observations
            WHERE observation_id = ?
            """,
            (observation_id,)
        ).fetchone()

    if row is None:
        raise HTTPException(
            status_code=404,
            detail="Observation not found"
        )

    path = (ROOT / row["file_path"]).resolve()

    if (
        not path.is_relative_to(OBSERVATIONS.resolve())
        or not path.is_file()
    ):
        raise HTTPException(
            status_code=404,
            detail="Media not available"
        )

    return FileResponse(path)