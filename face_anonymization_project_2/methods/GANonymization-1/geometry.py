"""Fit 3DDFA_V2 and cache matched native and mean-shape landmark pairs."""

import argparse
import csv
from pathlib import Path
import random
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "CelebA-HQ"
EVAL = ROOT.parent / "GANonymization" / "evaluation"
TDDFA_ROOT = ROOT / "assets" / "3DDFA_V2"
SIZE = 512


def load_fitter():
    sys.path.insert(0, str(EVAL / "vendor"))
    sys.path.insert(0, str(TDDFA_ROOT))
    from TDDFA import TDDFA

    with torch.no_grad():
        return TDDFA(arch="mobilenet", checkpoint_fp=str(TDDFA_ROOT / "weights/mb1_120x120.pth"))


def load_detector():
    import onnxruntime as ort
    from insightface.model_zoo.scrfd import SCRFD

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    session = ort.InferenceSession(
        str(EVAL / "models/buffalo_l/det_10g.onnx"),
        sess_options=options, providers=["CPUExecutionProvider"],
    )
    detector = SCRFD(session=session)
    detector.prepare(0, input_size=(320, 320), det_thresh=0.5)
    return detector


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unreadable image")
    return image


def write_image(path, image):
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"Cannot encode {path}")
    encoded.tofile(path)


def draw(points):
    canvas = np.zeros((SIZE, SIZE), dtype=np.uint8)
    points = np.rint(points).astype(np.int32)
    for start, end, closed in (
        (0, 17, False), (17, 22, False), (22, 27, False), (27, 31, False),
        (31, 36, False), (36, 42, True), (42, 48, True), (48, 60, True), (60, 68, True),
    ):
        cv2.polylines(canvas, [points[start:end]], closed, 255, 2, cv2.LINE_AA)
    for x, y in points:
        cv2.circle(canvas, (x, y), 3, 255, -1, cv2.LINE_AA)
    return canvas


@torch.inference_mode()
def prepare_one(path, fitter, detector):
    from insightface.utils.face_align import estimate_norm
    from utils.functions import crop_img

    image = read_image(path)
    faces, landmarks = detector.detect(image)
    if len(faces) == 0:
        raise ValueError("No SCRFD face")
    areas = (faces[:, 2] - faces[:, 0]) * (faces[:, 3] - faces[:, 1])
    face = int(areas.argmax())
    params, rois = fitter(image, [faces[face]])
    native = params[0]
    mean_shape = native.copy()
    mean_shape[12:52] = 0
    crop_extent = (0, 0, SIZE, SIZE)
    points = fitter.recon_vers([native, mean_shape], [crop_extent, crop_extent])
    points = np.stack([item[:2].T for item in points])
    if not np.isfinite(points).all() or np.any(points < -64) or np.any(points > SIZE + 64):
        raise ValueError("Landmark fit outside expected frame")
    x0, y0, x1, y1 = np.rint(rois[0]).astype(int)
    local_kps = (landmarks[face] - [x0, y0]) * [SIZE / (x1 - x0), SIZE / (y1 - y0)]
    arc_transform = estimate_norm(local_kps.astype(np.float32)).astype(np.float32)
    target = cv2.resize(crop_img(image, rois[0]), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    return target, points, arc_transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=2000)
    parser.add_argument("--val", type=int, default=400)
    parser.add_argument("--test", type=int, default=600)
    parser.add_argument("--seed", type=int, default=20261108)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with (DATA / "identity_split.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rng = random.Random(args.seed)
    requested = []
    for name in ("train", "val", "test"):
        group = [row for row in rows if row["split"] == name]
        requested.extend(sorted(rng.sample(group, min(getattr(args, name), len(group))),
                                key=lambda row: row["pair_id"]))
    args.out.mkdir(parents=True, exist_ok=True)
    fitter = load_fitter()
    detector = load_detector()
    with (args.out / "samples.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pair_id", "split", "identity_id", "status"])
        writer.writeheader()
        for index, row in enumerate(requested, 1):
            key = row["pair_id"]
            jpeg = args.out / f"{key}.jpg"
            coords = args.out / f"{key}.npz"
            status = "ok"
            if not (jpeg.is_file() and coords.is_file()):
                try:
                    target, points, transform = prepare_one(DATA / "images" / f"{key}.jpg", fitter, detector)
                    write_image(jpeg, target)
                    np.savez(coords, points=points, arc_transform=transform)
                except (ValueError, OSError, cv2.error) as exc:
                    status = str(exc)
            writer.writerow({field: row[field] for field in ("pair_id", "split", "identity_id")}
                            | {"status": status})
            if index % 100 == 0 or index == len(requested):
                handle.flush()
                print(f"geometry: {index}/{len(requested)}", flush=True)


if __name__ == "__main__":
    main()
