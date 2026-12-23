
from pathlib import Path
import asyncio
import os
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend"))
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["NUMBA_CACHE_DIR"] = "/tmp/biodiscover-numba"
from fastapi import FastAPI, UploadFile, File, Form, Request, HTTPException
from fastapi.responses import JSONResponse
app = FastAPI(title="BioDiscover AI acoustic inference")
gate = asyncio.Semaphore(1)

@app.middleware("http")
async def limit_upload(request: Request, call_next):
    if request.method == "POST":
        length = request.headers.get("content-length", "")
        if not length.isdecimal() or int(length) > 4_000_000:
            return JSONResponse(status_code=413, content={"detail":"4 MB maximum request size"})
        async with gate:
            return await call_next(request)
    return await call_next(request)

@app.get("/")
@app.get("/api/health")
def health():
    return {"status":"healthy","service":"BioDiscover AI Acoustic Backend","modality":"audio"}

def check(file):
    if Path(file.filename or "").suffix.lower() not in (".wav",".mp3",".flac",".ogg"):
        raise HTTPException(400,"Unsupported audio format")

@app.post("/api/predict")
@app.post("/api/predict/")
async def predict(file: UploadFile = File(...)):
    check(file)
    from routes.prediction import predict as run
    return await run(file)

@app.post("/api/custom-models/predict")
async def custom_predict(file: UploadFile = File(...)):
    check(file)
    from routes.custom_models import custom_predict as run
    return await run(file)

@app.post("/api/explain")
@app.post("/api/explain/")
async def explain(file: UploadFile = File(...), version: str = Form("1.0")):
    check(file)
    from routes.explanation import explain as run
    return await run(file, version)
