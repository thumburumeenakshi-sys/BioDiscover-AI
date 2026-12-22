
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from typing import Literal

from services.synthetic_service import (
    generate_synthetic_images,
    generate_synthetic_audio,
    generate_synthetic_metadata
)

router = APIRouter(
    prefix="/api/synthetic",
    tags=["Synthetic Data"]
)


class SyntheticRequest(BaseModel):

    modality: Literal["image", "audio", "metadata"]

    count: int = Field(
        default=10,
        ge=1,
        le=100
    )

    seed: int = Field(
        default=42,
        ge=0,
        le=4294967295
    )


@router.post("/generate")
async def generate_data(request: SyntheticRequest):

    generators = {
        "image": generate_synthetic_images,
        "audio": generate_synthetic_audio,
        "metadata": generate_synthetic_metadata
    }

    try:

        generator = generators[request.modality]

        result = await run_in_threadpool(
            generator,
            request.count,
            request.seed
        )

        return result

    except FileNotFoundError:

        raise HTTPException(
            status_code=404,
            detail="Required training dataset not found"
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Synthetic generation failed"
        )


@router.get("/types")
def get_generation_types():

    return {
        "types": [
            {
                "id": "image",
                "name": "Synthetic Images",
                "effects": [
                    "Fog",
                    "Low light",
                    "Blur",
                    "Occlusion"
                ]
            },
            {
                "id": "audio",
                "name": "Synthetic Acoustics",
                "effects": [
                    "Environmental noise mixing",
                    "Variable signal-to-noise ratio"
                ]
            },
            {
                "id": "metadata",
                "name": "Ecological Simulation",
                "effects": [
                    "Temperature",
                    "Humidity",
                    "Rainfall",
                    "Habitat"
                ]
            }
        ],
        "max_samples_per_request": 100
    }
