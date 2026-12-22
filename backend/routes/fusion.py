
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    HTTPException
)

from starlette.concurrency import run_in_threadpool

from services.prediction_service import predict_species
from services.fusion_service import fuse_predictions


router = APIRouter(
    prefix="/api/fusion",
    tags=["Multimodal AI Fusion"]
)

IMAGE_FORMATS = {
    ".jpg", ".jpeg", ".png", ".webp"
}

AUDIO_FORMATS = {
    ".wav", ".mp3", ".flac", ".ogg"
}

MAX_SIZE = 50 * 1024 * 1024


async def save_upload(file, directory, modality):

    extension = Path(
        file.filename or ""
    ).suffix.lower()

    allowed = (
        IMAGE_FORMATS
        if modality == "image"
        else AUDIO_FORMATS
    )

    if extension not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid {modality} file format"
        )

    path = Path(directory) / f"{modality}{extension}"

    size = 0

    with path.open("wb") as output:

        while chunk := await file.read(1024 * 1024):

            size += len(chunk)

            if size > MAX_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail=f"{modality} exceeds 50 MB"
                )

            output.write(chunk)

    if size == 0:
        raise HTTPException(
            status_code=400,
            detail=f"Empty {modality} file"
        )

    return path


@router.post("/analyze")
async def analyze_fusion(
    image: UploadFile | None = File(None),
    audio: UploadFile | None = File(None)
):

    if image is None and audio is None:
        raise HTTPException(
            status_code=400,
            detail="Upload at least one image or audio file"
        )

    try:

        with TemporaryDirectory() as directory:

            image_result = None
            audio_result = None

            if image is not None:

                image_path = await save_upload(
                    image,
                    directory,
                    "image"
                )

                image_result = await run_in_threadpool(
                    predict_species,
                    image_path,
                    "image"
                )

                image_result["filename"] = image.filename

            if audio is not None:

                audio_path = await save_upload(
                    audio,
                    directory,
                    "audio"
                )

                audio_result = await run_in_threadpool(
                    predict_species,
                    audio_path,
                    "audio"
                )

                audio_result["filename"] = audio.filename

            result = fuse_predictions(
                image=image_result,
                audio=audio_result
            )

            return result

    except HTTPException:
        raise

    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Trained model unavailable"
        )

    except Exception:
        raise HTTPException(
            status_code=422,
            detail="Unable to analyze multimodal evidence"
        )

    finally:

        if image is not None:
            await image.close()

        if audio is not None:
            await audio.close()


@router.get("/capabilities")
def fusion_capabilities():

    return {
        "success": True,
        "algorithm": "Confidence-aware decision fusion",
        "supported_modalities": ["image", "audio"],
        "single_modality_supported": True,
        "conflict_detection": True,
        "unknown_candidate_detection": True,
        "environmental_noise_handling": True,
        "explainable_decisions": True,
        "maximum_file_size_mb": 50
    }
