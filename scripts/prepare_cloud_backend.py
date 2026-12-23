"""Export a laptop-independent, limited public BioDiscover evaluation API.

Save inside BioDiscover-AI/scripts and run while the restricted local demo
(port 8001) is running. No raw datasets, private uploads, or secrets copied.
The original research backend is unchanged.
"""
from pathlib import Path
from datetime import datetime, timezone
import json
import re
import shutil
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "cloud_backend"
LOCAL = "http://127.0.0.1:8001"
ORIGIN = "https://bio-discover-ai.vercel.app"

REQUIRED = [
    "/api/models/metrics", "/api/custom-models/summary",
    "/api/evaluation/summary", "/api/ghost/dashboard",
    "/api/ghost/occupancy", "/api/ghost/trends",
    "/api/ghost/species-trends", "/api/ghost/regional-trends",
    "/api/ghost/audit-plan", "/api/ghost/audit-cases",
]
OPTIONAL = [
    "/api/discovery/clusters/image", "/api/discovery/clusters/audio",
    "/api/adaptive/summary", "/api/adaptive/labels",
    "/api/adaptive/queue", "/api/adaptive/training-history",
    "/api/adaptive/model-registry", "/api/adaptive/drift-history",
    "/api/datasets/formats", "/api/synthetic/types", "/api/fusion/capabilities",
]
REPORTS = {
    **{"/api/ghost/download/" + k:
       "datasets/ghost_population/results/" + v for k, v in {
        "occupancy": "blind_occupancy_predictions.csv",
        "trends": "ecological_trends.csv",
        "audit": "field_verification_plan.csv",
        "audit-cases": "field_verification_cases.csv",
    }.items()},
    **{"/api/evaluation/download/" + k:
       "backend/storage/evaluation/" + k + "_evaluation.json"
       for k in ("image", "audio", "fusion")},
    "/api/evaluation/download/summary":
        "backend/storage/evaluation/evaluation_summary.json",
}
SERVICE_NAMES = [
    "feature_service", "prediction_service", "advanced_feature_service",
    "custom_prediction_service", "fusion_service", "explanation_service",
]
ROUTE_NAMES = ["prediction", "custom_models", "fusion", "explanation"]

APP = r'''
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
'''

def read_local(path):
    with urllib.request.urlopen(LOCAL + path, timeout=180) as response:
        return json.load(response)


def copy(staging, rel):
    src = ROOT / rel
    if not src.is_file() or src.is_symlink():
        raise FileNotFoundError(rel)
    dest = staging / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return dest


def scrub(value):
    """Avoid exporting machine-specific absolute paths from public responses."""
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v) for v in value]
    if isinstance(value, str) and (
        re.match(r"^[A-Za-z]:[\\/]", value)
        or value.startswith(("/home/", "/Users/", "/tmp/"))
    ):
        return value.replace("\\", "/").rsplit("/", 1)[-1]
    return value


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def main():
    if not (ROOT / "backend/main.py").is_file():
        raise SystemExit("Save this script inside BioDiscover-AI/scripts first.")
    if TARGET.exists():
        raise SystemExit("cloud_backend already exists. Rename it before exporting again.")
    try:
        if read_local("/api/health").get("status") != "healthy":
            raise RuntimeError("Unhealthy local demo")
    except Exception:
        raise SystemExit("Start the restricted local demo on port 8001 before exporting.")
    with tempfile.TemporaryDirectory(prefix="cloud-export-", dir=ROOT) as tmp:
        staging = Path(tmp) / "cloud_backend"
        staging.mkdir()
        reports = {}
        for path in REQUIRED + OPTIONAL:
            print("Exporting", path, flush=True)
            try:
                data = read_local(path)
                if isinstance(data, dict) and data.get("success") is False:
                    raise RuntimeError("API returned success=false")
                reports[path] = scrub(data)
            except Exception as exc:
                if path in REQUIRED:
                    raise RuntimeError(f"Required report unavailable: {path}: {exc}") from exc
                print("  Optional report omitted:", exc, flush=True)
        write_json(staging / "snapshots.json", reports)
        downloads = {}
        for route, rel in REPORTS.items():
            if (ROOT / rel).is_file():
                target = copy(staging, rel)
                if target.suffix == ".json":
                    write_json(target, scrub(json.loads(target.read_text(encoding="utf-8-sig"))))
                elif target.suffix == ".csv":
                    # Ghost result files are challenge-derived, not raw media.
                    pass
                downloads[route] = rel
        write_json(staging / "downloads.json", downloads)
        for name in SERVICE_NAMES:
            copy(staging, f"backend/services/{name}.py")
        for name in ROUTE_NAMES:
            copy(staging, f"backend/routes/{name}.py")
        for directory in ("backend/services", "backend/routes"):
            (staging / directory / "__init__.py").touch()
        feature = staging / "backend/services/advanced_feature_service.py"
        feature.write_text(feature.read_text(encoding="utf-8").replace(
            "torch.set_num_threads(4)", "torch.set_num_threads(1)"), encoding="utf-8")
        for modality in ("image", "audio"):
            for version, suffixes in (("", ("model.joblib", "metrics.json")),
                                      ("v2/", ("model.joblib", "metrics.json", "thresholds.json"))):
                for suffix in suffixes:
                    rel = f"backend/storage/models/{version}{modality}_{suffix}"
                    path = copy(staging, rel)
                    if path.suffix == ".json":
                        write_json(path, scrub(json.loads(path.read_text(encoding="utf-8-sig"))))
        # Bundle the already-downloaded pretrained CPU weights to avoid a
        # third-party network fetch at evaluation time.
        name = "mobilenet_v3_small-047dcff4.pth"
        weights = Path.home() / ".cache/torch/hub/checkpoints" / name
        if not weights.is_file():
            import torch
            weights = Path(torch.hub.get_dir()) / "checkpoints" / name
        if not weights.is_file():
            raise FileNotFoundError("MobileNetV3 weights not found. Load the pretrained model locally first.")
        dest = staging / "torch_cache/hub/checkpoints" / name
        dest.parent.mkdir(parents=True)
        shutil.copy2(weights, dest)

        # Use installed versions for model serialization compatibility.
        # CPU-only Torch wheels; no Windows-specific packages or GPU runtime.
        from importlib.metadata import version
        packages = ["fastapi", "python-multipart", "numpy", "scipy", "scikit-learn",
                    "joblib", "librosa", "soundfile", "numba", "llvmlite",
                    "scikit-image", "pillow", "torch", "torchvision", "uvicorn"]
        pins = [f"{name}=={version(name)}" for name in packages]
        try:
            opencv = version("opencv-python")
        except Exception:
            opencv = version("opencv-python-headless")
        pins.append("opencv-python-headless==" + opencv)
        (staging / "requirements.txt").write_text(
            "--extra-index-url https://download.pytorch.org/whl/cpu\n" + "\n".join(pins) + "\n",
            encoding="utf-8")
        (staging / ".python-version").write_text("3.12\n", encoding="utf-8")
        (staging / "vercel.json").write_text(json.dumps({
            "functions": {"app.py": {"maxDuration": 300}}
        }, indent=2), encoding="utf-8")
        (staging / "app.py").write_text(APP, encoding="utf-8")
        write_json(staging / "deployment.json", {
            "mode": "public_cloud_evaluation",
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "snapshot_source": "Actual outputs from restricted local research demo",
            "saved_report_endpoints": sorted(reports),
            "live_inference": ["V1 image/audio", "V2 candidate image/audio", "fusion", "explanation"],
            "limitations": ["No persistent upload or training storage",
                            "Dataset modification, synthetic generation and adaptive writes are local only",
                            "Ecological reference coordinates are not bundled",
                            "4 MB total request body limit",
                            "V2 remains experimental; V3 not promoted"]
        })
        # Validate all exported Python source syntax, but never create .pyc.
        for p in staging.rglob("*.py"):
            compile(p.read_text(encoding="utf-8-sig"), str(p), "exec")
        all_files = [p for p in staging.rglob("*") if p.is_file()]
        for p in all_files:
            if p.stat().st_size > 90 * 1024 * 1024:
                raise RuntimeError(f"Too large for GitHub: {p.name}")
        size = sum(p.stat().st_size for p in all_files) / 1024**2
        shutil.move(str(staging), str(TARGET))
        print(f"\nCLOUD EXPORT READY: {len(all_files)} files, {size:.1f} MiB")
        print("Review cloud_backend/deployment.json and Git staged files before publishing.")
        print("No raw datasets, private adaptive storage, .env, or .venv copied.")
        print("Vercel build and live model inference are still to be verified.")


if __name__ == "__main__":
    main()
