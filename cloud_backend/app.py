
"""BioDiscover AI public evaluation deployment (read-only reports + inference)."""
from pathlib import Path
import asyncio
import json
import os
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend"))
os.environ["TORCH_HOME"] = str(ROOT / "torch_cache")
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["NUMBA_CACHE_DIR"] = "/tmp/biodiscover-numba"
os.environ["MPLCONFIGDIR"] = "/tmp/biodiscover-matplotlib"

from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

app = FastAPI(title="BioDiscover AI — Public Evaluation API")
report_data = json.loads((ROOT / "snapshots.json").read_text(encoding="utf-8"))
download_paths = json.loads((ROOT / "downloads.json").read_text(encoding="utf-8"))
metadata = json.loads((ROOT / "deployment.json").read_text(encoding="utf-8"))
gate = asyncio.Semaphore(1)

@app.middleware("http")
async def restrict_uploads(request: Request, call_next):
    if request.method == "POST":
        origin = request.headers.get("origin")
        if origin and origin != "https://bio-discover-ai.vercel.app":
            return JSONResponse(status_code=403, content={"detail": "Origin not permitted."})
        length = request.headers.get("content-length")
        if length and (not length.isdecimal() or int(length) > 4_000_000):
            return JSONResponse(status_code=413, content={"detail": "Cloud demo: combined upload limit is 4 MB."})
        async with gate:
            return await call_next(request)
    return await call_next(request)

app.add_middleware(CORSMiddleware,
    allow_origins=["https://bio-discover-ai.vercel.app"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"])

@app.get("/")
def home():
    return {"message": "BioDiscover AI Public Evaluation API", "status": "Running", "deployment": "/api/deployment"}

@app.get("/api/health")
def health():
    return {"status": "healthy", "service": "BioDiscover AI Backend", "mode": "cloud_evaluation"}

@app.get("/api/deployment")
def deployment():
    return metadata

@app.get("/api/fusion/capabilities")
def capabilities():
    result = dict(report_data.get("/api/fusion/capabilities", {}))
    result.update(success=True, supported_modalities=["image", "audio"], single_modality_supported=True)
    result.update(maximum_file_size_mb=4, ecological_context_supported=False)
    return result


# Audio inference is served by a separate lightweight cloud deployment.
from urllib.request import Request as OutgoingRequest, urlopen
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from uuid import uuid4
from starlette.concurrency import run_in_threadpool

AUDIO_URL = os.environ.get("AUDIO_API_URL", "https://biodiscover-ai-audio.vercel.app").rstrip("/")
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

def suffix(file):
    return Path(file.filename or "").suffix.lower()

def post_audio(path, data, extension, version=None):
    parsed = urlparse(AUDIO_URL)
    if parsed.scheme != "https" or not parsed.hostname or not parsed.hostname.endswith(".vercel.app"):
        raise HTTPException(503, "Cloud acoustic service URL is not configured.")
    boundary = uuid4().hex
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"sample{extension}\"\r\n"
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + data + b"\r\n"
    if version is not None:
        if version not in ("1.0","2.0"):
            raise HTTPException(400,"Unsupported model version")
        body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"version\"\r\n\r\n{version}\r\n").encode()
    body += f"--{boundary}--\r\n".encode()
    req = OutgoingRequest(AUDIO_URL + path, data=body, method="POST", headers={
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "Accept": "application/json",
    })
    try:
        with urlopen(req, timeout=270) as response:
            return json.load(response)
    except HTTPError as exc:
        try:
            detail = json.load(exc).get("detail", "Acoustic service unavailable")
        except Exception:
            detail = "Acoustic service unavailable"
        raise HTTPException(exc.code if 400 <= exc.code < 500 else 502, detail)
    except (URLError, TimeoutError, ValueError):
        raise HTTPException(503, "Acoustic service temporarily unavailable; retry shortly.")

async def remote_audio(file, path, version=None):
    extension = suffix(file)
    name = file.filename
    try:
        if extension not in AUDIO_EXTENSIONS:
            raise HTTPException(400, "Unsupported audio format")
        data = await file.read(3_990_000)
        if not data:
            raise HTTPException(400, "Empty file")
        if await file.read(1):
            raise HTTPException(413, "Cloud demo: combined upload limit is 4 MB.")
        result = await run_in_threadpool(post_audio, path, data, extension, version)
        if isinstance(result, dict) and "filename" in result:
            result["filename"] = name
        return result
    finally:
        await file.close()

@app.post("/api/predict")
@app.post("/api/predict/")
async def predict(file: UploadFile = File(...)):
    if suffix(file) in AUDIO_EXTENSIONS:
        return await remote_audio(file, "/api/predict")
    if suffix(file) not in IMAGE_EXTENSIONS:
        raise HTTPException(400,"Unsupported file format")
    from routes.prediction import predict as run
    return await run(file)

@app.post("/api/custom-models/predict")
async def custom_predict(file: UploadFile = File(...)):
    if suffix(file) in AUDIO_EXTENSIONS:
        return await remote_audio(file, "/api/custom-models/predict")
    if suffix(file) not in IMAGE_EXTENSIONS:
        raise HTTPException(400,"Unsupported file format")
    from routes.custom_models import custom_predict as run
    return await run(file)

@app.post("/api/fusion/analyze")
async def fusion(image: UploadFile | None = File(None),
                 audio: UploadFile | None = File(None),
                 state: str | None = Form(None, max_length=100),
                 habitat: str | None = Form(None, max_length=100),
                 season: str | None = Form(None, max_length=50),
                 latitude: float | None = Form(None, ge=-90, le=90),
                 longitude: float | None = Form(None, ge=-180, le=180)):
    from services.fusion_service import fuse_predictions
    try:
        if image is None and audio is None:
            raise HTTPException(400, "Upload at least one image or audio file")
        if (latitude is None) != (longitude is None):
            raise HTTPException(400, "Provide both latitude and longitude")
        if image is not None and suffix(image) not in IMAGE_EXTENSIONS:
            raise HTTPException(400,"Invalid image file format")
        if audio is not None and suffix(audio) not in AUDIO_EXTENSIONS:
            raise HTTPException(400,"Invalid audio file format")
        image_result = await predict(image) if image is not None else None
        audio_result = await remote_audio(audio, "/api/predict") if audio is not None else None
        context = {"state":state.strip() if state else None,
                   "habitat":habitat.strip() if habitat else None,
                   "season":season.strip() if season else None,
                   "latitude":latitude, "longitude":longitude}
        return await run_in_threadpool(fuse_predictions, image=image_result, audio=audio_result, context=context)
    finally:
        for file in (image, audio):
            if file is not None:
                await file.close()

@app.post("/api/explain")
@app.post("/api/explain/")
async def explain(file: UploadFile = File(...), version: str = Form("1.0")):
    if suffix(file) in AUDIO_EXTENSIONS:
        return await remote_audio(file, "/api/explain", version)
    if suffix(file) not in IMAGE_EXTENSIONS:
        raise HTTPException(400,"Unsupported file format")
    from routes.explanation import explain as run
    return await run(file, version)

@app.get("/api/{path:path}")
def saved_reports(path: str):
    key = "/api/" + path.rstrip("/")
    if key in download_paths:
        path = ROOT / download_paths[key]
        return FileResponse(path, filename=path.name)
    if key in report_data:
        return report_data[key]
    raise HTTPException(404, "This report is not included in the public cloud export.")

@app.post("/api/{path:path}")
async def local_only(path: str):
    raise HTTPException(403, "Training, dataset modification, synthetic generation and adaptive feedback require the local research workspace.")
