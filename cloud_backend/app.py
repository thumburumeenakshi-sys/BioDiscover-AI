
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

@app.post("/api/predict")
@app.post("/api/predict/")
async def predict(file: UploadFile = File(...)):
    from routes.prediction import predict as run
    return await run(file)

@app.post("/api/custom-models/predict")
async def custom_predict(file: UploadFile = File(...)):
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
    from routes.fusion import analyze_fusion
    return await analyze_fusion(image, audio, state, habitat, season, latitude, longitude)

@app.post("/api/explain")
@app.post("/api/explain/")
async def explain(file: UploadFile = File(...), version: str = Form("1.0")):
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
