from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_HOME = PROJECT_ROOT / ".models" / "deepface"
MODEL_HOME.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("DEEPFACE_HOME", str(MODEL_HOME))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(errors="replace")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_CASCADE_PATHS = (
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml",
    cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml",
)
_CASCADES = None
_MODEL_LOCK = threading.Lock()


@dataclass(frozen=True)
class FaceBox:
    x: int
    y: int
    width: int
    height: int
    score: float = 1.0

    @property
    def area(self) -> int:
        return self.width * self.height


def _load_cascades() -> tuple[cv2.CascadeClassifier, ...]:
    global _CASCADES
    if _CASCADES is None:
        classifiers = []
        for path in _CASCADE_PATHS:
            source = Path(path)
            # OpenCV FileStorage also fails on non-ASCII Windows paths.
            cache_dir = Path(tempfile.gettempdir()) / "privacy_face_haar"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cached_path = cache_dir / source.name
            if not cached_path.exists():
                shutil.copy2(source, cached_path)
            classifier = cv2.CascadeClassifier(str(cached_path))
            if not classifier.empty():
                classifiers.append(classifier)
        if not classifiers:
            raise RuntimeError("OpenCV face cascade files could not be loaded.")
        _CASCADES = tuple(classifiers)
    return _CASCADES


def _path_to_rgb(image_path: str | Path) -> np.ndarray:
    path = str(Path(image_path).expanduser().resolve())
    # cv2.imread is not Unicode-safe on some Windows/OpenCV builds.
    raw = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_image(image: str | Path | np.ndarray) -> np.ndarray:
    """Return an RGB uint8 image from a path or an in-memory image."""
    if isinstance(image, (str, Path)):
        return _path_to_rgb(image)
    array = np.asarray(image)
    if array.ndim == 2:
        array = cv2.cvtColor(array.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    elif array.ndim == 3 and array.shape[2] == 4:
        array = cv2.cvtColor(array.astype(np.uint8), cv2.COLOR_RGBA2RGB)
    elif array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Expected an RGB image, got shape {array.shape}.")
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def save_image(image: str | Path | np.ndarray, output_path: str | Path) -> Path:
    """Write an RGB image using a Unicode-safe Windows path."""
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(load_image(image), cv2.COLOR_RGB2BGR)
    extension = path.suffix.lower()
    if extension in {"", "."}:
        raise ValueError("Output image path must include an extension.")
    ok, encoded = cv2.imencode(extension, bgr)
    if not ok:
        raise RuntimeError(f"Could not encode output image: {path}")
    encoded.tofile(str(path))
    return path


def detect_faces(image: str | Path | np.ndarray) -> list[FaceBox]:
    """Detect frontal faces using OpenCV's bundled Haar cascades."""
    rgb = load_image(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    min_side = max(16, min(gray.shape[:2]) // 12)

    detections: list[tuple[int, int, int, int]] = []
    for classifier in _load_cascades():
        faces = classifier.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(min_side, min_side),
        )
        detections = [tuple(map(int, item)) for item in faces]
        if detections:
            break

    boxes = [
        FaceBox(x=x, y=y, width=w, height=h)
        for x, y, w, h in detections
    ]
    return sorted(boxes, key=lambda box: box.area, reverse=True)


def _padded_crop(
    image: np.ndarray,
    box: FaceBox,
    padding_ratio: float = 0.22,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width = image.shape[:2]
    pad_x = int(box.width * padding_ratio)
    pad_y = int(box.height * padding_ratio)
    x1 = max(0, box.x - pad_x)
    y1 = max(0, box.y - pad_y)
    x2 = min(width, box.x + box.width + pad_x)
    y2 = min(height, box.y + box.height + pad_y)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid face crop.")
    return image[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


def _blur_region(region: np.ndarray, strength: int) -> np.ndarray:
    kernel = max(3, int(strength) * 2 + 1)
    return cv2.GaussianBlur(region, (kernel, kernel), sigmaX=0)


def _mosaic_region(region: np.ndarray, strength: int) -> np.ndarray:
    height, width = region.shape[:2]
    factor = max(2, int(strength))
    small_width = max(1, width // factor)
    small_height = max(1, height // factor)
    small = cv2.resize(
        region,
        (small_width, small_height),
        interpolation=cv2.INTER_LINEAR,
    )
    return cv2.resize(
        small,
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    )


def _bilateral_region(region: np.ndarray, strength: int) -> np.ndarray:
    diameter = max(5, int(strength))
    sigma = max(10, int(strength) * 5)
    filtered = cv2.bilateralFilter(region, diameter, sigma, sigma)
    # Quantization strips fine identity texture while retaining strong face contours.
    quantized = (filtered // 32) * 32 + 16
    return np.clip(quantized, 0, 255).astype(np.uint8)


def anonymize_image(
    image: str | Path | np.ndarray,
    method: str = "mosaic",
    strength: int = 18,
) -> tuple[np.ndarray, list[FaceBox]]:
    """
    Anonymize detected faces and return the RGB image plus face boxes.

    Methods:
      - mosaic: irreversible local pixelation baseline.
      - blur: strong Gaussian blur baseline.
      - solid: gray redaction mask baseline.
      - bilateral: edge-preserving texture reduction demo; privacy is weaker.
    """
    rgb = load_image(image)
    boxes = detect_faces(rgb)
    if not boxes:
        raise ValueError(
            "No frontal face detected. Crop the face closer or use a clearer image."
        )

    output = rgb.copy()
    method = method.lower()
    strength = max(2, int(strength))
    for box in boxes:
        region = output[
            box.y : box.y + box.height,
            box.x : box.x + box.width,
        ]
        if method == "mosaic":
            replacement = _mosaic_region(region, strength)
        elif method == "blur":
            replacement = _blur_region(region, strength)
        elif method == "solid":
            replacement = np.full_like(region, 96)
        elif method == "bilateral":
            replacement = _bilateral_region(region, strength)
        else:
            raise ValueError(
                f"Unknown anonymization method: {method}. "
                "Choose mosaic, blur, solid, or bilateral."
            )
        output[
            box.y : box.y + box.height,
            box.x : box.x + box.width,
        ] = replacement
    return output, boxes


def _deepface():
    try:
        from deepface import DeepFace
    except ImportError as exc:
        raise RuntimeError(
            "DeepFace is not installed. Run start.ps1 or install requirements.txt."
        ) from exc
    return DeepFace


def _model_input(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(load_image(image), cv2.COLOR_RGB2BGR)


def _largest_face_crop(
    image: str | Path | np.ndarray,
    box: FaceBox | None = None,
) -> np.ndarray:
    rgb = load_image(image)
    if box is None:
        faces = detect_faces(rgb)
        if not faces:
            raise ValueError("No face detected for model analysis.")
        box = faces[0]
    crop, _ = _padded_crop(rgb, box)
    return crop


def analyze_emotion(image: str | Path | np.ndarray) -> dict:
    """Predict a cropped face; retain percent-valued label/confidence/scores."""
    from .emotion import analyze_emotions
    return analyze_emotions([image])[0]


def analyze_emotions(images: Iterable[str | Path | np.ndarray]) -> list[dict]:
    """Batch cropped faces using the same selected backend."""
    from .emotion import analyze_emotions as predict
    return predict(images)


def _analyze_emotion_deepface(image: str | Path | np.ndarray) -> dict:
    """Explicit legacy backend, selected only through config.json."""
    DeepFace = _deepface()
    bgr = _model_input(image)
    with _MODEL_LOCK:
        result = DeepFace.analyze(
            img_path=bgr,
            actions=("emotion",),
            detector_backend="skip",
            enforce_detection=False,
            align=False,
            silent=True,
        )
    if isinstance(result, list):
        result = result[0]
    scores = {
        key: round(float(value), 4)
        for key, value in result["emotion"].items()
    }
    dominant = str(result["dominant_emotion"])
    return {
        "label": dominant,
        "confidence": scores.get(dominant, 0.0),
        "scores": scores,
    }


def _normalize_embedding(values: Iterable[float]) -> np.ndarray:
    vector = np.asarray(list(values), dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError("Face embedding has zero norm.")
    return vector / norm


def extract_identity_embedding(
    image: str | Path | np.ndarray,
    model_name: str = "ArcFace",
) -> np.ndarray:
    """Return a normalized identity embedding for a cropped face."""
    DeepFace = _deepface()
    bgr = _model_input(image)
    with _MODEL_LOCK:
        result = DeepFace.represent(
            img_path=bgr,
            model_name=model_name,
            detector_backend="skip",
            enforce_detection=False,
            align=False,
            l2_normalize=False,
        )
    if isinstance(result, list):
        result = result[0]
    return _normalize_embedding(result["embedding"])


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.dot(left, right))


def analyze_image_pair(
    image: str | Path | np.ndarray,
    method: str = "mosaic",
    strength: int = 18,
    identity_model: str = "ArcFace",
    include_models: bool = True,
) -> dict:
    """Anonymize an image and optionally compare identity and emotion outputs."""
    rgb = load_image(image)
    anonymized, boxes = anonymize_image(rgb, method, strength)
    result = {
        "method": method,
        "strength": int(strength),
        "faces": [asdict(box) for box in boxes],
        "anonymized_image": anonymized,
    }
    if not include_models:
        return result

    comparison = compare_image_pair(
        original=rgb,
        anonymized=anonymized,
        identity_model=identity_model,
        anonymized_box=boxes[0],
    )
    result.update(comparison)
    return result


def compare_image_pair(
    original: str | Path | np.ndarray,
    anonymized: str | Path | np.ndarray,
    identity_model: str = "ArcFace",
    anonymized_box: FaceBox | None = None,
) -> dict:
    """Compare emotion and identity outputs for an existing image pair."""
    original_rgb = load_image(original)
    anonymized_rgb = load_image(anonymized)
    original_faces = detect_faces(original_rgb)
    if not original_faces:
        raise ValueError("No face detected in the original image.")
    if anonymized_box is None:
        anonymized_faces = detect_faces(anonymized_rgb)
        if not anonymized_faces:
            raise ValueError("No face detected in the anonymized image.")
        anonymized_box = anonymized_faces[0]

    original_crop = _largest_face_crop(original_rgb, original_faces[0])
    anonymized_crop = _largest_face_crop(anonymized_rgb, anonymized_box)

    original_emotion, anonymized_emotion = analyze_emotions(
        [original_crop, anonymized_crop]
    )
    original_embedding = extract_identity_embedding(original_crop, identity_model)
    anonymized_embedding = extract_identity_embedding(
        anonymized_crop, identity_model
    )
    identity_similarity = cosine_similarity(
        original_embedding, anonymized_embedding
    )

    return {
        "identity": {
            "model": identity_model,
            "similarity": round(identity_similarity, 4),
            "distance": round(1.0 - identity_similarity, 4),
            "interpretation": (
                "identity_similarity_low_is_better_for_privacy"
            ),
        },
        "emotion": {
            "original": original_emotion,
            "anonymized": anonymized_emotion,
            "consistent": (
                original_emotion["label"] == anonymized_emotion["label"]
            ),
            "confidence_change": round(
                anonymized_emotion["confidence"]
                - original_emotion["confidence"],
                4,
            ),
        },
    }


def _iter_images(root: str | Path) -> list[Path]:
    path = Path(root).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return sorted(
        item
        for item in path.rglob("*")
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
    )


def _identity_files(root: str | Path) -> list[tuple[str, Path]]:
    root_path = Path(root).expanduser().resolve()
    records = []
    for identity_dir in sorted(p for p in root_path.iterdir() if p.is_dir()):
        for image_path in _iter_images(identity_dir):
            records.append((identity_dir.name, image_path))
    if not records:
        raise ValueError(
            "Expected <root>/<identity>/*.jpg for identity evaluation."
        )
    return records


def _embedding_for_file(
    image_path: Path,
    identity_model: str,
) -> np.ndarray:
    rgb = load_image(image_path)
    crop = _largest_face_crop(rgb)
    return extract_identity_embedding(crop, identity_model)


def _build_centroids(
    reference_root: str | Path,
    identity_model: str,
) -> tuple[list[str], np.ndarray]:
    grouped: dict[str, list[np.ndarray]] = {}
    for label, image_path in _identity_files(reference_root):
        grouped.setdefault(label, []).append(
            _embedding_for_file(image_path, identity_model)
        )
    labels = sorted(grouped)
    centroids = [
        _normalize_embedding(np.mean(grouped[label], axis=0))
        for label in labels
    ]
    return labels, np.stack(centroids)


def _predict_identity(
    embedding: np.ndarray,
    labels: list[str],
    centroids: np.ndarray,
) -> tuple[str, float]:
    similarities = centroids @ embedding
    index = int(np.argmax(similarities))
    return labels[index], float(similarities[index])


def evaluate_identity_directory(
    reference_root: str | Path,
    original_test_root: str | Path,
    anonymized_test_root: str | Path,
    method: str = "mosaic",
    strength: int = 18,
    identity_model: str = "ArcFace",
    limit: int = 0,
) -> dict:
    """
    Evaluate privacy loss on identity-labelled face folders.

    If anonymized_test_root does not contain a matching file, the original test
    image is anonymized on the fly. Directory labels are used as ground truth.
    """
    from sklearn.metrics import accuracy_score, f1_score

    labels, centroids = _build_centroids(reference_root, identity_model)
    original_root = Path(original_test_root).expanduser().resolve()
    anonymized_root = Path(anonymized_test_root).expanduser().resolve()
    records = _identity_files(original_root)
    if limit > 0:
        records = records[:limit]

    y_true: list[str] = []
    original_predictions: list[str] = []
    anonymized_predictions: list[str] = []
    similarities: list[tuple[float, float]] = []
    processed = 0

    for label, original_path in records:
        relative = original_path.relative_to(original_root)
        paired_path = anonymized_root / relative
        original_rgb = load_image(original_path)
        has_paired_file = (
            paired_path.exists()
            and paired_path.resolve() != original_path.resolve()
        )
        if has_paired_file:
            anonymized_rgb = load_image(paired_path)
            if anonymized_rgb.shape != original_rgb.shape:
                anonymized_rgb = cv2.resize(
                    anonymized_rgb,
                    (original_rgb.shape[1], original_rgb.shape[0]),
                )
        else:
            anonymized_rgb, _ = anonymize_image(
                original_rgb, method=method, strength=strength
            )

        faces = detect_faces(original_rgb)
        if not faces:
            continue
        original_crop = _largest_face_crop(original_rgb, faces[0])
        anonymized_crop = _largest_face_crop(anonymized_rgb, faces[0])
        original_embedding = extract_identity_embedding(
            original_crop, identity_model
        )
        anonymized_embedding = extract_identity_embedding(
            anonymized_crop, identity_model
        )
        original_label, original_score = _predict_identity(
            original_embedding, labels, centroids
        )
        anonymized_label, anonymized_score = _predict_identity(
            anonymized_embedding, labels, centroids
        )
        y_true.append(label)
        original_predictions.append(original_label)
        anonymized_predictions.append(anonymized_label)
        similarities.append(
            (
                cosine_similarity(original_embedding, anonymized_embedding),
                original_score,
            )
        )
        processed += 1

    if not y_true:
        raise ValueError("No faces were processed in identity evaluation.")

    original_accuracy = float(
        accuracy_score(y_true, original_predictions)
    )
    anonymized_accuracy = float(
        accuracy_score(y_true, anonymized_predictions)
    )
    return {
        "task": "identity",
        "processed": processed,
        "identities": len(labels),
        "original_accuracy": round(original_accuracy, 4),
        "anonymized_accuracy": round(anonymized_accuracy, 4),
        "accuracy_drop": round(
            original_accuracy - anonymized_accuracy, 4
        ),
        "original_macro_f1": round(
            float(
                f1_score(
                    y_true,
                    original_predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            4,
        ),
        "anonymized_macro_f1": round(
            float(
                f1_score(
                    y_true,
                    anonymized_predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            4,
        ),
        "mean_original_to_anonymized_similarity": round(
            float(np.mean([value[0] for value in similarities])), 4
        ),
    }


def evaluate_emotion_directory(
    original_root: str | Path,
    anonymized_root: str | Path,
    method: str = "mosaic",
    strength: int = 18,
    limit: int = 0,
) -> dict:
    """
    Compare emotion predictions for matching original and anonymized images.

    Ground-truth folder labels are optional. If present, accuracy is reported.
    """
    original_root = Path(original_root).expanduser().resolve()
    anonymized_root = Path(anonymized_root).expanduser().resolve()
    original_paths = _iter_images(original_root)
    if limit > 0:
        original_paths = original_paths[:limit]

    same_prediction = 0
    probability_l1_drop = []
    comparisons = []
    truth = []
    predictions = []
    processed = 0

    for original_path in original_paths:
        relative = original_path.relative_to(original_root)
        paired_path = anonymized_root / relative
        original_rgb = load_image(original_path)
        has_paired_file = (
            paired_path.exists()
            and paired_path.resolve() != original_path.resolve()
        )
        if has_paired_file:
            anonymized_rgb = load_image(paired_path)
            if anonymized_rgb.shape != original_rgb.shape:
                anonymized_rgb = cv2.resize(
                    anonymized_rgb,
                    (original_rgb.shape[1], original_rgb.shape[0]),
                )
        else:
            anonymized_rgb, _ = anonymize_image(
                original_rgb, method=method, strength=strength
            )

        faces = detect_faces(original_rgb)
        if not faces:
            continue
        original_crop = _largest_face_crop(original_rgb, faces[0])
        anonymized_crop = _largest_face_crop(anonymized_rgb, faces[0])
        original_result, anonymized_result = analyze_emotions(
            [original_crop, anonymized_crop]
        )
        consistent = original_result["label"] == anonymized_result["label"]
        same_prediction += int(consistent)

        keys = original_result["scores"].keys()
        distance = sum(
            abs(
                original_result["scores"][key]
                - anonymized_result["scores"][key]
            )
            for key in keys
        ) / 100.0
        probability_l1_drop.append(float(distance))
        comparisons.append(
            {
                "file": str(relative),
                "original": original_result["label"],
                "anonymized": anonymized_result["label"],
                "consistent": consistent,
            }
        )
        truth.append(original_path.parent.name)
        predictions.append(original_result["label"])
        processed += 1

    if processed == 0:
        raise ValueError("No faces were processed in emotion evaluation.")

    result = {
        "task": "emotion",
        "processed": processed,
        "consistency_rate": round(same_prediction / processed, 4),
        "mean_probability_l1_difference": round(
            float(np.mean(probability_l1_drop)), 4
        ),
        "examples": comparisons[:100],
    }
    if len(set(truth)) > 1:
        from sklearn.metrics import accuracy_score

        result["original_label_accuracy"] = round(
            float(accuracy_score(truth, predictions)), 4
        )
    return result
