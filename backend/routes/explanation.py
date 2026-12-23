from pathlib import Path
from tempfile import TemporaryDirectory
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from starlette.concurrency import run_in_threadpool
from services.prediction_service import predict_species
from services.custom_prediction_service import predict_custom_species
from services.explanation_service import explain_prediction

router = APIRouter(prefix='/api/explain', tags=['Explainable AI'])

@router.post('/')
async def explain(file: UploadFile = File(...), version: str = Form('1.0')):
    try:
        suffix = Path(file.filename or '').suffix.lower()
        modality = 'image' if suffix in {'.jpg','.jpeg','.png','.webp'} else 'audio' if suffix in {'.wav','.mp3','.flac','.ogg'} else None
        if modality is None or version not in {'1.0','2.0'}:
            raise HTTPException(400,'Unsupported format or model version')
        with TemporaryDirectory() as directory:
            path = Path(directory) / ('observation'+suffix)
            size = 0
            with path.open('wb') as out:
                while chunk := await file.read(1024*1024):
                    size += len(chunk)
                    if size > 50*1024*1024: raise HTTPException(413,'Maximum size is 50 MB')
                    out.write(chunk)
            if not size: raise HTTPException(400,'Empty file')
            predict = predict_species if version == '1.0' else predict_custom_species
            prediction = await run_in_threadpool(predict,path,modality)
            explanation = await run_in_threadpool(explain_prediction,path,modality,prediction)
            return {'success':True,'prediction':prediction,'explanation':explanation}
    except HTTPException: raise
    except FileNotFoundError: raise HTTPException(404,'Model unavailable')
    except Exception: raise HTTPException(422,'Unable to explain observation')
    finally: await file.close()
