
from functools import lru_cache
from pathlib import Path
import threading
import numpy as np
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


def extract_advanced_audio_features(file_path):
    raise ValueError('Use acoustic cloud service')

def extract_advanced_features(file_path, modality):

    if modality == "image":

        return extract_advanced_image_features(
            file_path
        )

    if modality == "audio":

        return extract_advanced_audio_features(
            file_path
        )

    raise ValueError(
        f"Unsupported modality: {modality}"
    )
