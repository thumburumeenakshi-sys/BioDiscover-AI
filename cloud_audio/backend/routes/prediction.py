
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

router = APIRouter(
    prefix="/api/predict",
    tags=["Species Recognition"]
)

IMAGE_FORMATS = {
    ".jpg", ".jpeg", ".png", ".webp"
}

AUDIO_FORMATS = {
    ".wav", ".mp3", ".flac", ".ogg"
}

MAX_SIZE = 50 * 1024 * 1024


@router.post("/")
async def predict(file: UploadFile = File(...)):

    extension = Path(
        file.filename or ""
    ).suffix.lower()

    if extension in IMAGE_FORMATS:
        modality = "image"

    elif extension in AUDIO_FORMATS:
        modality = "audio"

    else:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format"
        )

    try:

        with TemporaryDirectory() as directory:

            path = Path(directory) / f"sample{extension}"

            size = 0

            with path.open("wb") as output:

                while chunk := await file.read(1024 * 1024):

                    size += len(chunk)

                    if size > MAX_SIZE:
                        raise HTTPException(
                            status_code=413,
                            detail="Maximum file size is 50 MB"
                        )

                    output.write(chunk)

            if size == 0:
                raise HTTPException(
                    status_code=400,
                    detail="Empty file"
                )

            result = await run_in_threadpool(
                predict_species,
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
            detail="Trained model unavailable"
        )

    except Exception:

        raise HTTPException(
            status_code=422,
            detail="Unable to process the uploaded file"
        )

    finally:
        await file.close()
