from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parent
VENDOR_ROOT = PROJECT_ROOT / "vendor" / "GANonymization"
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / ".models" / "GANonymization" / "GANonymization_25.ckpt"
)
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".models" / "matplotlib"))
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(VENDOR_ROOT))

from privacy_face.core import detect_faces, load_image, save_image  # noqa: E402
from lib.transform.facial_landmarks_478_transformer import (  # noqa: E402
    FacialLandmarks478,
)
from lib.transform.face_crop_transformer import FaceCrop  # noqa: E402
from lib.transform.zero_padding_resize_transformer import (  # noqa: E402
    ZeroPaddingResize,
)
from lib.models.pix2pix import Pix2Pix  # noqa: E402
from torchvision import transforms  # noqa: E402


def _face_crop_bgr(
    rgb: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Use the official RetinaFace-aligned crop, with Haar as an offline fallback."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    try:
        faces = FaceCrop(align=True)(bgr)
        if faces:
            return faces[0], "retinaface"
    except Exception:
        pass

    boxes = detect_faces(rgb)
    if not boxes:
        raise ValueError("No frontal face detected for GANonymization.")
    box = boxes[0]
    height, width = rgb.shape[:2]
    pad_x = int(box.width * 0.08)
    pad_y = int(box.height * 0.08)
    x1 = max(0, box.x - pad_x)
    y1 = max(0, box.y - pad_y)
    x2 = min(width, box.x + box.width + pad_x)
    y2 = min(height, box.y + box.height + pad_y)
    crop_rgb = rgb[y1:y2, x1:x2].copy()
    return cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR), "haar_fallback"


def anonymize(
    input_path: str | Path,
    output_path: str | Path,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    image_size: int = 512,
    device: str = "cpu",
) -> dict:
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"GANonymization checkpoint not found: {checkpoint}"
        )
    if checkpoint.stat().st_size < 600 * 1024 * 1024:
        raise ValueError(
            "GANonymization checkpoint is incomplete. "
            f"Current size: {checkpoint.stat().st_size / 1024**2:.1f} MB."
        )

    rgb = load_image(input_path)
    face_bgr, detector = _face_crop_bgr(rgb)
    padded = ZeroPaddingResize(image_size)(face_bgr)
    landmarks = FacialLandmarks478()(padded)
    if not np.any(landmarks):
        raise ValueError(
            "MediaPipe could not extract landmarks from the detected face."
        )

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Resize((image_size, image_size)),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    tensor = transform(landmarks).unsqueeze(0)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

    target_device = torch.device(device)
    model = Pix2Pix.load_from_checkpoint(
        checkpoint_path=str(checkpoint),
        map_location=torch.device("cpu"),
        device=str(target_device),
    )
    model.to(target_device)
    model.eval()
    with torch.inference_mode():
        generated = model(tensor.to(target_device))
    output = torch.squeeze(generated.detach().cpu(), 0)
    output = (output + 1) / 2
    output = torch.clamp(output, 0, 1)
    output_rgb = (
        output.permute(1, 2, 0).mul(255).round().byte().numpy()
    )
    saved_path = save_image(output_rgb, output_path)
    return {
        "backend": "GANonymization",
        "detector": detector,
        "checkpoint": str(checkpoint),
        "faces_original_size": [int(rgb.shape[1]), int(rgb.shape[0])],
        "input_face_size": [
            int(face_bgr.shape[1]),
            int(face_bgr.shape[0]),
        ],
        "output_size": [int(output_rgb.shape[1]), int(output_rgb.shape[0])],
        "output_path": str(saved_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the official GANonymization checkpoint locally."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument(
        "--device",
        default="cpu",
        help="PyTorch device, for example cpu or cuda.",
    )
    args = parser.parse_args()
    result = anonymize(
        input_path=args.input,
        output_path=args.output,
        checkpoint_path=args.model,
        image_size=args.image_size,
        device=args.device,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
