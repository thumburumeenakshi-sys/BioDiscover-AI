
from typing import Literal

from fastapi import APIRouter, HTTPException
from starlette.concurrency import run_in_threadpool

from services.discovery_service import discover_patterns

router = APIRouter(
    prefix="/api/discovery",
    tags=["Unknown Species Discovery"]
)


@router.get("/clusters/{modality}")
async def get_clusters(
    modality: Literal["image", "audio"]
):

    try:

        return await run_in_threadpool(
            discover_patterns,
            modality
        )

    except FileNotFoundError:

        raise HTTPException(
            status_code=404,
            detail="Unknown dataset not found"
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )
