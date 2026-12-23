"""Prepare the Vercel frontend and run a temporary, restricted local demo backend.

Run from the BioDiscover-AI project: python scripts/prepare_public_demo.py
The server uses a disposable copy of selected project files, not the live
training workspace. It listens only on loopback port 8001. Start a tunnel
separately only after checking health and the displayed demo restrictions.
"""
from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = "https://bio-discover-ai.vercel.app"
PORT = 8001
API = r'(import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "")'
QUOTED_URL = re.compile(r"""(["'])http://(?:127\.0\.0\.1|localhost):8000([^"'\r\n]*)\1""")
TEMPLATE_URL = re.compile(r"`http://(?:127\.0\.0\.1|localhost):8000")


def rewrite_source(source):
    output = []
    for line in source.splitlines(keepends=True):
        if "VITE_API_URL" not in line:
            line = QUOTED_URL.sub(
                lambda match: "(" + API + " + " + json.dumps(match.group(2)) + ")",
                line,
            )
            line = TEMPLATE_URL.sub(lambda _: "`${" + API + "}", line)
            line = line.replace(
                "Local research workspace. API: http://127.0.0.1:8000. Public deployment requires separate configuration.",
                "Research workspace. API connectivity is configured for the current environment.",
            )
        output.append(line)
    return "".join(output)


def patch_frontend():
    changed = []
    for path in sorted((ROOT / "frontend/src").rglob("*")):
        if not path.is_file() or path.suffix not in {".jsx", ".js", ".tsx", ".ts"}:
            continue
        source = path.read_text(encoding="utf-8")
        edited = rewrite_source(source)
        if edited != source:
            path.write_text(edited, encoding="utf-8")
            changed.append(str(path.relative_to(ROOT)))
    print("Frontend API configuration:")
    for path in changed:
        print("  Updated:", path)
    if not changed:
        print("  No changes required (already configured).")


PUBLIC_WRAPPER = r'''
"""Restricted, disposable hackathon demo. Not a hardened production server."""
import re
import time
from collections import deque

from fastapi import Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from main import app

ORIGIN = "https://bio-discover-ai.vercel.app"
# Only explicit public operations. No model retraining, feedback, observation
# media, or access to the original workspace/private review database.
GET_PATHS = {
    "/api/health",
    "/api/datasets/formats",
    "/api/synthetic/types",
    "/api/models/metrics",
    "/api/fusion/capabilities",
    "/api/custom-models/summary",
    "/api/evaluation/summary",
    "/api/discovery/clusters/image",
    "/api/discovery/clusters/audio",
    "/api/ghost/dashboard",
    "/api/ghost/occupancy",
    "/api/ghost/trends",
    "/api/ghost/species-trends",
    "/api/ghost/regional-trends",
    "/api/ghost/audit-plan",
    "/api/ghost/audit-cases",
    "/api/adaptive/summary",
    "/api/adaptive/labels",
    "/api/adaptive/queue",
    "/api/adaptive/training-history",
    "/api/adaptive/model-registry",
    "/api/adaptive/drift-history",
}
POST_PATHS = {
    "/api/datasets/upload",
    "/api/synthetic/generate",
    "/api/predict",
    "/api/fusion/analyze",
    "/api/custom-models/predict",
    "/api/explain",
}

GET_PATTERNS = (
    re.compile(r"/api/ghost/download/(occupancy|trends|audit|audit-cases)"),
    re.compile(r"/api/evaluation/download/(image|audio|fusion|summary|image-test|audio-test|image-unknown|audio-unknown)"),
    re.compile(r"/api/datasets/[0-9a-f]{32}/spectrogram"),
)
POST_PATTERNS = (
    re.compile(r"/api/datasets/[0-9a-f]{32}/(optimize|augment|spectrogram)"),
)


def allowed(method, path):
    if method == "GET":
        return path in GET_PATHS or any(p.fullmatch(path) for p in GET_PATTERNS)
    if method == "POST":
        return path in POST_PATHS or any(p.fullmatch(path) for p in POST_PATTERNS)
    return False


calls = deque()
writes = deque()
active_posts = 0
total_post_bytes = 0
total_posts = 0
MAX_BODY = 12 * 1024 * 1024
MAX_TOTAL_BODY = 256 * 1024 * 1024


def error(status, detail):
    return JSONResponse(status_code=status, content={"detail": detail})


@app.middleware("http")
async def demo_guard(request: Request, call_next):
    global active_posts, total_post_bytes, total_posts
    method = request.method
    path = request.url.path.rstrip("/") or "/"
    if not allowed(method, path):
        return error(403, "This operation is restricted in the temporary public demo. Use the local research workspace.")
    origin = request.headers.get("origin")
    if origin and origin != ORIGIN:
        return error(403, "Origin not permitted for this demo.")
    now = time.monotonic()
    while calls and calls[0] < now - 60:
        calls.popleft()
    while writes and writes[0] < now - 60:
        writes.popleft()
    if len(calls) >= 150:
        return error(429, "Demo traffic limit reached; try again in a minute.")
    calls.append(now)
    if method != "POST":
        return await call_next(request)

    if len(writes) >= 16 or active_posts >= 2 or total_posts >= 100:
        return error(429, "Public demo processing limit reached; retry later or use the local workspace.")
    raw_length = request.headers.get("content-length")
    if raw_length is None and any(p.fullmatch(path) for p in POST_PATTERNS):
        raw_length = "0"
    if raw_length is None or not raw_length.isdecimal():
        return error(411, "Content-Length required in public demo.")
    size = int(raw_length)
    if size > MAX_BODY or total_post_bytes + size > MAX_TOTAL_BODY:
        return error(413, "Public demo upload limit reached (12 MB per request).")
    writes.append(now)
    active_posts += 1
    total_posts += 1
    total_post_bytes += size
    try:
        return await call_next(request)
    finally:
        active_posts -= 1


# This middleware is outermost so even restricted/error responses have CORS.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[ORIGIN],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)
'''


def copy_source(demo):
    # Copy tracked backend source only, never .venv, .env, or storage.
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "backend"], cwd=ROOT
    ).decode("utf-8").split("\0")
    for rel in files:
        if not rel:
            continue
        path = Path(rel)
        if "storage" in path.parts or any(p.startswith(".") for p in path.parts):
            continue
        source = ROOT / path
        if source.is_file() and not source.is_symlink():
            output = demo / path
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, output)
    if not (demo / "backend/main.py").is_file():
        raise RuntimeError("backend/main.py is not tracked. Commit project source first.")


def copy_data(demo):
    # Everything here remains on this laptop. The public API can return only
    # the allowlisted outputs (including the challenge-derived reports).
    # Existing private adaptive database and uploaded files are NOT copied.
    selected = [
        "backend/storage/models",
        "backend/storage/evaluation",
        "datasets/raw",
        "datasets/processed",
        "datasets/splits",
        "datasets/ghost_population/results",
    ]

    def ignore(directory, names):
        return {name for name in names
                if name.startswith(".") or name in {"__pycache__", "adaptive"}
                or (Path(directory) / name).is_symlink()}

    for rel in selected:
        source = ROOT / rel
        target = demo / rel
        if source.is_dir() and not source.is_symlink():
            print("  Copying:", rel, flush=True)
            shutil.copytree(source, target, ignore=ignore)
        else:
            print("  Not found (related demo feature may be unavailable):", rel, flush=True)
    if not (demo / "backend/storage/models").is_dir():
        raise RuntimeError("Trained model directory missing. Cannot serve the AI demo.")
    if not (demo / "datasets/splits/train.csv").is_file():
        raise RuntimeError("Train split missing. Cannot prepare demo.")


def main():
    if not (ROOT / "frontend/src/App.jsx").is_file():
        raise RuntimeError("Save this script inside the project's scripts/ folder.")
    patch_frontend()
    print("\nPreparing a disposable public demo copy; this can take a little time.", flush=True)
    with tempfile.TemporaryDirectory(prefix="BioDiscover-public-demo-") as directory:
        demo = Path(directory)
        copy_source(demo)
        copy_data(demo)
        wrapper = demo / "backend/public_demo.py"
        wrapper.write_text(PUBLIC_WRAPPER, encoding="utf-8")
        print("\nRESTRICTED PUBLIC DEMO", flush=True)
        print("Local health: http://127.0.0.1:8001/api/health", flush=True)
        print("Allowed frontend:", FRONTEND, flush=True)
        print("Adaptive observation/feedback/retraining disabled; no prior private uploads copied.", flush=True)
        print("Do not upload private data; the temporary public endpoint is not authenticated.", flush=True)
        print("Keep this terminal open. Ctrl+C stops the demo.", flush=True)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        subprocess.run([
            sys.executable, "-m", "uvicorn", "public_demo:app",
            "--host", "127.0.0.1", "--port", str(PORT),
            "--workers", "1", "--limit-concurrency", "16",
            "--proxy-headers", "--forwarded-allow-ips", "127.0.0.1",
        ], cwd=demo / "backend", env=env, check=True)


if __name__ == "__main__":
    main()
