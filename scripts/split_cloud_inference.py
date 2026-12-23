"""Split the public evaluation API into image and acoustic Vercel services.
Run inside the existing BioDiscover-AI venv; no new packages or retraining.
"""
from pathlib import Path
import json
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / "cloud_backend"
AUDIO = ROOT / "cloud_audio"
IMAGE_SERVICE = "https://biodiscover-ai-audio.vercel.app"

AUDIO_APP = r'''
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
'''

GATEWAY = r'''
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
'''

def fail_fn(name, message):
    return f"\ndef {name}(file_path):\n    raise ValueError({message!r})\n"

def remove_imports(text, prefixes):
    return "\n".join(line for line in text.splitlines()
                     if not any(line.startswith(prefix) for prefix in prefixes)) + "\n"

def separate_services(project, modality):
    services = project / "backend/services"
    basic = services / "feature_service.py"
    advanced = services / "advanced_feature_service.py"
    explanation = services / "explanation_service.py"
    s = basic.read_text(encoding="utf-8")
    a = advanced.read_text(encoding="utf-8")
    explain = explanation.read_text(encoding="utf-8")
    if modality == "image":
        s = s[:s.index("def extract_audio_features(")] + fail_fn("extract_audio_features", "Use acoustic cloud service")
        s = remove_imports(s, ("import librosa",))
        end = a.index("def extract_advanced_features(")
        a = a[:a.index("def extract_advanced_audio_features(")] + fail_fn("extract_advanced_audio_features", "Use acoustic cloud service") + "\n" + a[end:]
        a = remove_imports(a, ("import librosa",))
        explain = remove_imports(explain, ("import librosa", "import soundfile"))
    else:
        s = "import numpy as np\nimport librosa\n" + fail_fn("extract_image_features", "Use visual cloud service") + "\n" + s[s.index("def extract_audio_features("):]
        a = "import numpy as np\nimport librosa\n" + fail_fn("extract_advanced_image_features", "Use visual cloud service") + "\n" + a[a.index("def extract_advanced_audio_features("):]
        explain = remove_imports(explain, ("from PIL import ",))
    for p, content in ((basic,s),(advanced,a),(explanation,explain)):
        compile(content,str(p),"exec")
        p.write_text(content,encoding="utf-8")

def main():
    if not (IMAGE / "mobilenet_features.onnx").is_file():
        raise SystemExit("Run the ONNX lightening script successfully first.")
    if AUDIO.exists():
        raise SystemExit("cloud_audio already exists. Export script stopped to avoid overwriting it.")
    app = (IMAGE / "app.py").read_text(encoding="utf-8")
    start = app.index('@app.post("/api/predict")')
    end = app.index('@app.get("/api/{path:path}")')
    new_app = app[:start] + GATEWAY + "\n" + app[end:]
    compile(new_app,"app.py","exec")
    compile(AUDIO_APP,"audio/app.py","exec")
    dependencies = (IMAGE / "requirements.txt").read_text(encoding="utf-8").splitlines()

    with tempfile.TemporaryDirectory(prefix="split-cloud-",dir=ROOT) as tmp:
        tmp = Path(tmp)
        visual = tmp / "cloud_backend"
        acoustic = tmp / "cloud_audio"
        shutil.copytree(IMAGE, visual, ignore=shutil.ignore_patterns("__pycache__",".vercel",".venv"))
        acoustic.mkdir()
        for sub in ("services","routes"):
            shutil.copytree(visual / "backend" / sub, acoustic / "backend" / sub,
                            ignore=shutil.ignore_patterns("__pycache__"))
        # Only audio model artifacts required by the acoustic service.
        for src in (visual / "backend/storage/models").rglob("audio_*"):
            if src.is_file():
                target = acoustic / src.relative_to(visual)
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(src,target)
        for p in (visual / "backend/storage/models").rglob("audio_*.joblib"):
            p.unlink()
        separate_services(visual,"image")
        separate_services(acoustic,"audio")

        # Dependencies no longer used by selected features are intentionally omitted.
        image_exclude = ("librosa==","soundfile==","numba==","llvmlite==")
        audio_exclude = ("opencv-python-headless==","scikit-image==","pillow==")
        for p, excludes in ((visual,image_exclude),(acoustic,audio_exclude)):
            (p / "requirements.txt").write_text("\n".join(line for line in dependencies
                if not line.startswith(excludes))+"\n",encoding="utf-8")
        for name in (".python-version","vercel.json"):
            shutil.copy2(visual/name,acoustic/name)
        (visual/"app.py").write_text(new_app,encoding="utf-8")
        (acoustic/"app.py").write_text(AUDIO_APP,encoding="utf-8")

        deployment = visual / "deployment.json"
        data = json.loads(deployment.read_text(encoding="utf-8"))
        data["cloud_inference_architecture"] = {
            "gateway": "Visual inference and saved reports",
            "acoustic_service": IMAGE_SERVICE,
            "audio_configuration": "AUDIO_API_URL environment variable may override URL",
            "fusion": "Visual and acoustic predictions combined by original decision fusion"
        }
        deployment.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
        for p in list(visual.rglob("*.py")) + list(acoustic.rglob("*.py")):
            compile(p.read_text(encoding="utf-8-sig"),str(p),"exec")
        # Commit both completed folders only after preparation succeeded.
        backup = tmp / "previous_cloud_backend"
        IMAGE.rename(backup)
        try:
            visual.rename(IMAGE)
            acoustic.rename(AUDIO)
        except Exception:
            if IMAGE.exists():
                shutil.rmtree(IMAGE)
            backup.rename(IMAGE)
            raise
    print("\nSPLIT CLOUD READY")
    print("cloud_backend: image inference + existing reports + acoustic gateway")
    print("cloud_audio: audio inference, V1/V2 and explanation")
    print("No changes to original local training code or models.")
    print("Deploy cloud_audio as biodiscover-ai-audio on Vercel Hobby.")
    print("If its URL differs, set AUDIO_API_URL on the cloud_backend project.")

if __name__ == "__main__":
    main()
