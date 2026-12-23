"""Convert BioDiscover's public MobileNet extractor to ONNX for Vercel.
Run from the project with the original Python venv activated.
This changes cloud_backend only, never the training workspace.
"""
from pathlib import Path
import importlib.util
import json
import os
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CLOUD = ROOT / "cloud_backend"
SERVICE = CLOUD / "backend/services/advanced_feature_service.py"

HEADER = r'''
from functools import lru_cache
from pathlib import Path
import threading
import numpy as np
import librosa
import cv2
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
LOCK = threading.Lock()

@lru_cache(maxsize=1)
def load_image_extractor():
    net = cv2.dnn.readNetFromONNX(str(ROOT / "mobilenet_features.onnx"))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net

def extract_advanced_image_features(file_path):
    net = load_image_extractor()
    with Image.open(file_path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        image = ImageOps.pad(image, (256, 256), color=(128, 128, 128))
        # MobileNet_V3_Small_Weights.DEFAULT: resize to 256, center crop
        # to 224, convert uint8 RGB to [0,1], then ImageNet normalization.
        image = image.crop((16, 16, 240, 240))
        arr = np.asarray(image, dtype=np.float32) / np.float32(255)
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = ((arr - mean) / std).transpose(2, 0, 1)[None, ...].copy()
    with LOCK:
        net.setInput(tensor)
        features = net.forward().reshape(-1)
    norm = np.linalg.norm(features)
    if norm > 0:
        features = features / norm
    return features.astype(np.float32)

'''

def main():
    if not SERVICE.is_file():
        raise SystemExit("No cloud_backend found. Run the cloud export first.")
    import torch
    import cv2
    import numpy as np
    import onnx
    from PIL import Image
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

    weights = MobileNet_V3_Small_Weights.DEFAULT
    cached = CLOUD / "torch_cache/hub/checkpoints/mobilenet_v3_small-047dcff4.pth"
    if cached.is_file():
        os.environ["TORCH_HOME"] = str(CLOUD / "torch_cache")
    torch.set_num_threads(1)
    model = mobilenet_v3_small(weights=weights).eval()
    model.classifier = torch.nn.Identity()
    transform = weights.transforms()
    if list(transform.resize_size) != [256] or list(transform.crop_size) != [224]:
        raise RuntimeError(f"Unexpected pretrained transform: {transform}")
    if list(transform.mean) != [0.485, 0.456, 0.406] or list(transform.std) != [0.229, 0.224, 0.225]:
        raise RuntimeError("Unexpected pretrained normalization.")

    # Always derive the audio implementation from the unchanged local code.
    original = (ROOT / "backend/services/advanced_feature_service.py").read_text(encoding="utf-8")
    audio = original[original.index("def extract_advanced_audio_features("):]
    source = HEADER + audio
    compile(source, str(SERVICE), "exec")

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        output = folder / "mobilenet_features.onnx"
        print("Exporting the original MobileNetV3 feature extractor...", flush=True)
        with torch.no_grad():
            torch.onnx.export(model, torch.zeros(1,3,224,224), str(output),
                              input_names=["image"], output_names=["embedding"],
                              opset_version=12, dynamo=False, do_constant_folding=True)
        onnx.checker.check_model(str(output))
        net = cv2.dnn.readNetFromONNX(str(output))

        from PIL import ImageOps
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        # Validate feature equivalence using real repository images when present,
        # plus deterministic synthetic inputs. Do not copy the images.
        candidates = []
        for p in (ROOT / "datasets").rglob("*"):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                candidates.append(p)
                if len(candidates) >= 8:
                    break
        rng = np.random.default_rng(42)
        images = [(f"synthetic check {i}", Image.fromarray(rng.integers(
            0,256,(180+i*20, 320, 3), dtype=np.uint8))) for i in range(3)]
        for p in candidates:
            try:
                with Image.open(p) as raw:
                    images.append((p.name, ImageOps.exif_transpose(raw).convert("RGB")))
            except Exception:
                continue
        checked = []
        for name, img in images:
            im = ImageOps.pad(img.convert("RGB"), (256,256), color=(128,128,128))
            with torch.inference_mode():
                expected = model(transform(im).unsqueeze(0)).numpy().reshape(-1)
            arr = np.asarray(im.crop((16,16,240,240)), dtype=np.float32)/np.float32(255)
            tensor = ((arr-mean)/std).transpose(2,0,1)[None,...].copy()
            net.setInput(tensor)
            actual = net.forward().reshape(-1)
            expected /= max(float(np.linalg.norm(expected)),1e-12)
            actual /= max(float(np.linalg.norm(actual)),1e-12)
            error = float(np.max(np.abs(expected-actual)))
            cos = float(np.dot(expected,actual))
            print(f"  {name}: embedding error={error:.7f}, cosine={cos:.8f}")
            if not np.isfinite(error) or error > 0.0005 or cos < 0.9999:
                raise RuntimeError("ONNX/OpenCV equivalence failed; existing cloud backend unchanged.")
            checked.append(error)

        # Retain original model classifier and every audio feature implementation.
        # Only the cloud image representation runtime changes.
        shutil.copy2(output, CLOUD / "mobilenet_features.onnx")
        SERVICE.write_text(source, encoding="utf-8")
        requirements = CLOUD / "requirements.txt"
        lines = requirements.read_text(encoding="utf-8").splitlines()
        lines = [line for line in lines
                 if not line.startswith(("torch==", "torchvision==", "--extra-index-url"))]
        requirements.write_text("\n".join(lines) + "\n", encoding="utf-8")
        config_path = CLOUD / "vercel.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config.setdefault("functions", {}).setdefault("app.py", {})["excludeFiles"] = (
            "{**/tests/**,**/test/**,**/testdata/**,**/test_data/**,"
            "**/__pycache__/**,**/*.pyc,**/*.h,**/*.hpp,**/*.a,**/include/**,"
            "**/cv2/data/**,**/sklearn/datasets/images/**,**/skimage/data/**}"
        )
        config_path.write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")
        # Remove copied weights only after ONNX validation; original cache untouched.
        cache = CLOUD / "torch_cache"
        if cache.is_dir():
            shutil.rmtree(cache)
        deploy = CLOUD / "deployment.json"
        data = json.loads(deploy.read_text(encoding="utf-8"))
        data["cloud_image_runtime"] = "ONNX MobileNetV3 via OpenCV DNN (same pretrained weights)"
        data["onnx_local_equivalence_checks"] = len(checked)
        data["onnx_max_normalized_embedding_error"] = max(checked)
        deploy.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
        print("\nLIGHTWEIGHT CLOUD READY")
        print(f"ONNX size: {(CLOUD/'mobilenet_features.onnx').stat().st_size/1024**2:.2f} MiB")
        print("Original classifiers, audio code, reports and local models unchanged.")
        print("Cloud bundle rebuild and cloud inference still need verification.")

if __name__ == "__main__":
    main()
