
from fastapi import APIRouter, UploadFile, File, HTTPException
from starlette.concurrency import run_in_threadpool
from pathlib import Path
from uuid import uuid4

from services.dataset_service import analyze_dataset
from services.optimization_service import optimize_dataset
from services.augmentation_service import augment_dataset
from services.spectrogram_service import generate_spectrogram
from fastapi.responses import FileResponse

router = APIRouter(
    prefix="/api/datasets",
    tags=["Dataset Studio"]
)

STORAGE = Path(__file__).resolve().parents[1] / "storage"

ALLOWED_FORMATS = {
    ".jpg": "images",
    ".jpeg": "images",
    ".png": "images",
    ".webp": "images",
    ".wav": "audio",
    ".mp3": "audio",
    ".flac": "audio",
    ".ogg": "audio",
    ".csv": "metadata"
}

MAX_FILE_SIZE = 50 * 1024 * 1024


@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):

    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format"
        )

    folder = STORAGE / ALLOWED_FORMATS[extension]
    folder.mkdir(parents=True, exist_ok=True)

    dataset_id = uuid4().hex
    file_path = folder / f"{dataset_id}{extension}"

    file_size = 0

    try:
        with file_path.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                file_size += len(chunk)

                if file_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds 50 MB limit"
                    )

                output.write(chunk)

        if file_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Empty file"
            )

        analysis = await run_in_threadpool(
            analyze_dataset, file_path
        )

        return {
            "success": True,
            "message": "Dataset uploaded and analyzed",
            "dataset_id": dataset_id,
            "filename": file.filename,
            "file_size": file_size,
            "analysis": analysis
        }

    except HTTPException:
        file_path.unlink(missing_ok=True)
        raise

    except Exception:
        file_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=422,
            detail="Unable to analyze the uploaded file"
        )

    finally:
        await file.close()


@router.get("/formats")
def supported_formats():
    return {
        "images": ["jpg", "jpeg", "png", "webp"],
        "audio": ["wav", "mp3", "flac", "ogg"],
        "metadata": ["csv"],
        "max_file_size_mb": 50
    }

@router.post("/{dataset_id}/optimize")
async def optimize_uploaded_dataset(dataset_id: str):

    if len(dataset_id) != 32 or any(
        c not in "0123456789abcdef"
        for c in dataset_id
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid dataset ID"
        )

    input_path = None

    for folder in ["images", "audio", "metadata"]:

        matches = list(
            (STORAGE / folder).glob(f"{dataset_id}.*")
        )

        if matches:
            input_path = matches[0]
            break

    if input_path is None:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found"
        )

    output_folder = STORAGE / "optimized"
    output_folder.mkdir(parents=True, exist_ok=True)

    extension = input_path.suffix.lower()

    if extension in [".wav", ".mp3", ".flac", ".ogg"]:
        extension = ".wav"

    elif extension in [".jpg", ".jpeg", ".png", ".webp"]:
        extension = ".png"

    output_path = (
        output_folder / f"{dataset_id}{extension}"
    )

    try:
        result = await run_in_threadpool(
            optimize_dataset,
            input_path,
            output_path
        )

        return {
            "success": True,
            "dataset_id": dataset_id,
            "optimized_file": output_path.name,
            "result": result
        }

    except Exception:
        output_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=422,
            detail="Dataset optimization failed"
        )

@router.post("/{dataset_id}/augment")
async def augment_uploaded_dataset(dataset_id: str):

    if len(dataset_id) != 32 or any(
        c not in "0123456789abcdef"
        for c in dataset_id
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid dataset ID"
        )

    input_path = None

    for folder in ["images", "audio"]:

        matches = list(
            (STORAGE / folder).glob(
                f"{dataset_id}.*"
            )
        )

        if matches:
            input_path = matches[0]
            break

    if input_path is None:
        raise HTTPException(
            status_code=404,
            detail="Image or audio dataset not found"
        )

    output_folder = (
        STORAGE / "augmented" / dataset_id
    )

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    try:
        result = await run_in_threadpool(
            augment_dataset,
            input_path,
            output_folder
        )

        return {
            "success": True,
            "dataset_id": dataset_id,
            "message": "Augmentation completed",
            "result": result
        }

    except Exception:
        raise HTTPException(
            status_code=422,
            detail="Dataset augmentation failed"
        )

@router.post("/{dataset_id}/spectrogram")
async def create_spectrogram(dataset_id: str):

    if len(dataset_id) != 32 or any(
        c not in "0123456789abcdef"
        for c in dataset_id
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid dataset ID"
        )

    matches = list(
        (STORAGE / "audio").glob(f"{dataset_id}.*")
    )

    if not matches:
        raise HTTPException(
            status_code=404,
            detail="Audio dataset not found"
        )

    input_path = matches[0]

    output_path = (
        STORAGE / "spectrograms" /
        f"{dataset_id}.png"
    )

    try:
        result = await run_in_threadpool(
            generate_spectrogram,
            input_path,
            output_path
        )

        return {
            "success": True,
            "dataset_id": dataset_id,
            "result": result,
            "spectrogram_url": (
                f"/api/datasets/{dataset_id}/spectrogram"
            )
        }

    except Exception:
        output_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=422,
            detail="Spectrogram generation failed"
        )


@router.get("/{dataset_id}/spectrogram")
def view_spectrogram(dataset_id: str):

    if len(dataset_id) != 32 or any(
        c not in "0123456789abcdef"
        for c in dataset_id
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid dataset ID"
        )

    file_path = (
        STORAGE / "spectrograms" /
        f"{dataset_id}.png"
    )

    if not file_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Spectrogram not found"
        )

    return FileResponse(
        file_path,
        media_type="image/png"
    )
