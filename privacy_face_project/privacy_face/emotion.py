"""Frozen ensemble adapter: scores/confidence are percent; probabilities are fractions."""
from __future__ import annotations
import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Iterable
import numpy as np
from PIL import Image
from . import config

CLASSES = ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral")
_LOCK = threading.RLock()
_CACHED_MODEL = None
_CACHED_KEY = None
MODEL_CONFIG = Path(__file__).resolve().parent / "fer2013/eight_branch.json"


def _settings() -> tuple[str, str]:
    values = config.section("emotion")
    backend = values.get("backend", "fer2013_eight")
    device = values.get("device", "cpu")
    if backend not in ("fer2013_eight", "deepface"):
        raise ValueError(f"Unsupported emotion backend: {backend!r}")
    if not isinstance(device, str) or not (
        device == "cpu" or device == "cuda" or
        (device.startswith("cuda:") and device[5:].isdigit())
    ):
        raise ValueError("emotion.device must be cpu, cuda, or cuda:<index>.")
    return backend, device


def _get_model(device: str):
    """Called under _LOCK; no training or downloads."""
    global _CACHED_MODEL, _CACHED_KEY
    model_config = MODEL_CONFIG
    key = (str(model_config), hashlib.sha256(model_config.read_bytes()).hexdigest(), device)
    if key == _CACHED_KEY and _CACHED_MODEL is not None:
        return _CACHED_MODEL
    settings = json.loads(model_config.read_text(encoding="utf-8"))
    for member in settings["members"]:
        path = (model_config.parent / member["checkpoint"]).resolve()
        if not path.is_file():
            raise RuntimeError(
                f"Missing FER2013 checkpoint {member['name']}: {path}. "
                "Run git lfs install and git lfs pull at the repository root."
            )
        with path.open("rb") as handle:
            pointer = handle.read(128).startswith(b"version https://git-lfs.github.com/spec/v1")
        if pointer:
            raise RuntimeError(
                f"{member['name']} is a Git LFS pointer, not downloaded weights. "
                "Run git lfs pull at the repository root; no fallback model was used."
            )
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config.PROJECT_ROOT / ".models/ultralytics"))
    try:
        from .fer2013.predict_eight import EightBranchFER
    except ImportError as exc:
        raise RuntimeError(
            "FER2013 dependencies are missing. Install requirements-emotion.txt "
            "in the application environment."
        ) from exc
    model = EightBranchFER(config=model_config, device=device)
    _CACHED_MODEL, _CACHED_KEY = model, key
    return model


def analyze_emotions(images: Iterable[str | Path | np.ndarray]) -> list[dict]:
    """Predict cropped faces together with the same model and preprocessing."""
    images = list(images)
    if not images:
        return []
    backend, device = _settings()
    from .core import load_image, _analyze_emotion_deepface
    if backend == "deepface":
        return [_analyze_emotion_deepface(image) for image in images]
    faces = [Image.fromarray(load_image(image)) for image in images]
    with _LOCK:
        model = _get_model(device)
        probabilities = model.predict_proba(faces, mode="eight").numpy()
    if probabilities.shape != (len(faces), 7) or not np.isfinite(probabilities).all():
        raise RuntimeError("Invalid FER2013 probabilities.")
    if (probabilities < 0).any() or not np.allclose(probabilities.sum(1), 1, atol=1e-6):
        raise RuntimeError("FER2013 probabilities are not normalized.")
    results = []
    for row in probabilities:
        index = int(row.argmax())
        fractions = {name: float(row[j]) for j, name in enumerate(CLASSES)}
        scores = {name: round(100 * value, 4) for name, value in fractions.items()}
        results.append({
            "label": CLASSES[index],
            "confidence": scores[CLASSES[index]],
            "scores": scores,
            "probabilities": fractions,
            "backend": "fer2013_eight",
            "score_scale": "percent",
        })
    return results
