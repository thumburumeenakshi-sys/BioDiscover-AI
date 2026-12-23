
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    HTTPException
)

from starlette.concurrency import (
    run_in_threadpool
)

from services.custom_prediction_service import (
    predict_custom_species,
    load_json
)


router = APIRouter(
    prefix="/api/custom-models",
    tags=["Custom AI Models"]
)


ROOT = Path(__file__).resolve().parents[2]

MODELS = ROOT / "backend/storage/models"

V2 = MODELS / "v2"

MAX_SIZE = 50 * 1024 * 1024

IMAGE_FORMATS = {
    ".jpg", ".jpeg", ".png", ".webp"
}

AUDIO_FORMATS = {
    ".wav", ".mp3", ".flac", ".ogg"
}


# ==========================================
# MODEL COMPARISON API
# ==========================================

@router.get("/summary")
def custom_model_summary():

    try:

        result = {
            "success": True,
            "active_version": "1.0",
            "candidate_version": "2.0",
            "modalities": {}
        }

        for modality in ["image", "audio"]:

            baseline = load_json(
                MODELS / f"{modality}_metrics.json"
            )

            candidate = load_json(
                V2 / f"{modality}_metrics.json"
            )

            thresholds = load_json(
                V2 / f"{modality}_thresholds.json"
            )

            result["modalities"][modality] = {
                "baseline": baseline,
                "candidate": candidate,
                "thresholds": thresholds,

                "accuracy_improvement": round(
                    candidate["accuracy"]
                    - baseline["accuracy"],
                    4
                ),

                "deployment_ready": False
            }

        return result

    except FileNotFoundError:

        raise HTTPException(
            status_code=404,
            detail="Model reports not available"
        )


# ==========================================
# EXPERIMENTAL V2 PREDICTION
# ==========================================

@router.post("/predict")
async def custom_predict(
    file: UploadFile = File(...)
):

    try:

        suffix = Path(
            file.filename or ""
        ).suffix.lower()

        if suffix in IMAGE_FORMATS:

            modality = "image"

        elif suffix in AUDIO_FORMATS:

            modality = "audio"

        else:

            raise HTTPException(
                status_code=400,
                detail="Unsupported file format"
            )

        with TemporaryDirectory() as directory:

            path = (
                Path(directory)
                / f"sample{suffix}"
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

                    if size > MAX_SIZE:

                        raise HTTPException(
                            status_code=413,
                            detail="File exceeds 50 MB"
                        )

                    output.write(chunk)

            if size == 0:

                raise HTTPException(
                    status_code=400,
                    detail="Empty file"
                )

            result = await run_in_threadpool(
                predict_custom_species,
                path,
                modality
            )

            result["filename"] = file.filename

            return result

    except HTTPException:

        raise

    except FileNotFoundError:

        raise HTTPException(
            status_code=404,
            detail="Candidate model unavailable"
        )

    except Exception as error:

        raise HTTPException(
            status_code=422,
            detail=f"Prediction failed: {error}"
        )

    finally:

        await file.close()
