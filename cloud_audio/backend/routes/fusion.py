from pathlib import Path
from tempfile import TemporaryDirectory
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from starlette.concurrency import run_in_threadpool
from services.prediction_service import predict_species
from services.fusion_service import fuse_predictions

router = APIRouter(prefix='/api/fusion', tags=['Multimodal AI Fusion'])
IMAGE_FORMATS = {'.jpg','.jpeg','.png','.webp'}
AUDIO_FORMATS = {'.wav','.mp3','.flac','.ogg'}
MAX_SIZE = 50 * 1024 * 1024

async def save_upload(file, directory, modality):
    extension = Path(file.filename or '').suffix.lower()
    if extension not in (IMAGE_FORMATS if modality=='image' else AUDIO_FORMATS):
        raise HTTPException(400, f'Invalid {modality} file format')
    path = Path(directory) / f'{modality}{extension}'
    size = 0
    with path.open('wb') as output:
        while chunk := await file.read(1024*1024):
            size += len(chunk)
            if size > MAX_SIZE:
                raise HTTPException(413, f'{modality} exceeds 50 MB')
            output.write(chunk)
    if not size:
        raise HTTPException(400, f'Empty {modality} file')
    return path

@router.post('/analyze')
async def analyze_fusion(
    image: UploadFile | None = File(None),
    audio: UploadFile | None = File(None),
    state: str | None = Form(None, max_length=100),
    habitat: str | None = Form(None, max_length=100),
    season: str | None = Form(None, max_length=50),
    latitude: float | None = Form(None, ge=-90, le=90),
    longitude: float | None = Form(None, ge=-180, le=180)
):
    try:
        if image is None and audio is None:
            raise HTTPException(400, 'Upload at least one image or audio file')
        if (latitude is None) != (longitude is None):
            raise HTTPException(400, 'Provide both latitude and longitude')
        context = {'state':state.strip() if state else None,'habitat':habitat.strip() if habitat else None,'season':season.strip() if season else None,'latitude':latitude,'longitude':longitude}
        with TemporaryDirectory() as directory:
            results = {}
            for modality,file in [('image',image),('audio',audio)]:
                if file is not None:
                    path = await save_upload(file,directory,modality)
                    result = await run_in_threadpool(predict_species,path,modality)
                    result['filename'] = file.filename
                    results[modality] = result
            return await run_in_threadpool(fuse_predictions, context=context, **results)
    except HTTPException:
        raise
    except FileNotFoundError:
        raise HTTPException(404, 'Trained model unavailable')
    except Exception:
        raise HTTPException(422, 'Unable to analyze multimodal evidence')
    finally:
        for file in (image,audio):
            if file is not None:
                await file.close()

@router.get('/capabilities')
def fusion_capabilities():
    return {'success':True,'algorithm':'Confidence-aware decision fusion','supported_modalities':['image','audio'],'single_modality_supported':True,'conflict_detection':True,'unknown_candidate_detection':True,'environmental_noise_handling':True,'explainable_decisions':True,'maximum_file_size_mb':50,'ecological_context_supported':True,'ecological_fields':['state','habitat','season','latitude','longitude'],'reference_type':'GBIF presence-only occurrence records'}
