"""Choose one generated training-side face with a low nearest-neighbor ArcFace score."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.utils.data import DataLoader

from fit import FacePairs, unpack
from geometry import ROOT, load_detector, read_image
from identity import ArcFace


@torch.inference_mode()
def collect(arc, cache, split):
    data = FacePairs(cache, split, 1)
    loader = DataLoader(data, batch_size=16, num_workers=1, pin_memory=True)
    result = []
    for batch in loader:
        _, face, theta, _ = unpack(batch)
        result.append(arc(face, theta).cpu().numpy())
    labels = [row["identity_id"] for row in data.rows]
    return np.concatenate(result), labels


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    baseline = ROOT.parent / "GANonymization/head_segmentation_run/delivery"
    with (baseline / "pairs.csv").open(encoding="utf-8-sig", newline="") as handle:
        baseline_pairs = {row["pair_id"]: row["anonymized_path"] for row in csv.DictReader(handle)}
    arc = ArcFace().cuda()
    detector = load_detector()
    from insightface.utils.face_align import norm_crop

    train, _ = collect(arc, args.geometry, "train")
    validation, labels = collect(arc, args.geometry, "val")
    validation_cosine = validation @ validation.T
    row, col = np.triu_indices(len(validation), 1)
    identities = np.array(labels)
    negatives = np.sort(validation_cosine[row, col][identities[row] != identities[col]])
    threshold = float(np.nextafter(negatives[-int(0.01 * len(negatives)) - 1], np.float32(np.inf)))
    gallery = np.concatenate([train, validation])
    candidates = []
    train_rows = FacePairs(args.geometry, "train", 1, with_alignment=False).rows
    for sample in train_rows[:80]:
        key = sample["pair_id"]
        if key not in baseline_pairs:
            continue
        path = baseline / baseline_pairs[key]
        image = read_image(path)
        boxes, points = detector.detect(image)
        if len(boxes) != 1 or boxes[0, 4] < 0.8:
            continue
        crop = norm_crop(image, points[0])
        tensor = torch.from_numpy(crop.transpose(2, 0, 1)).unsqueeze(0).cuda().float() / 127.5 - 1
        vector = arc(tensor).cpu().numpy()[0]
        candidates.append((float(np.max(gallery @ vector)), key, path, vector))
    if not candidates:
        raise ValueError("No eligible generated target candidate")
    distance, key, path, vector = min(candidates, key=lambda item: (item[0], item[1]))
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, args.out / "reference.png")
    np.savez(args.out / "reference.npz", vector=vector, threshold=np.float32(threshold))
    summary = {"source": "GANonymization B0 output on a training input",
               "source_pair_id": key, "target_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "candidates": len(candidates), "arcface_train_val_gallery": len(gallery),
               "closest_cosine": distance, "arcface_validation_threshold_far_1pct": threshold,
               "nearest_exceeds_threshold": distance >= threshold}
    (args.out / "reference.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
