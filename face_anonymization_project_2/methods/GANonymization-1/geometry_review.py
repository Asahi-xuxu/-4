"""Summarize cached geometry and inspect both matched point maps."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from geometry import draw


def aperture(points):
    inner_lip_gap = np.linalg.norm(points[:, [61, 62, 63]] - points[:, [67, 66, 65]], axis=2)
    lip_width = np.linalg.norm(points[:, 48] - points[:, 54], axis=1).clip(1)
    return inner_lip_gap.mean(axis=1) / lip_width


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with (args.geometry / "samples.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    summary = {}
    args.output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        group = [row for row in rows if row["split"] == split]
        valid = [row["pair_id"] for row in group if row["status"] == "ok"]
        points = np.stack([np.load(args.geometry / f"{key}.npz")["points"] for key in valid])
        native = aperture(points[:, 0])
        mean = aperture(points[:, 1])
        summary[split] = {
            "attempted": len(group), "valid": len(valid),
            "failures": dict(Counter(row["status"] for row in group if row["status"] != "ok")),
            "mean_landmark_displacement_px": float(np.linalg.norm(points[:, 0] - points[:, 1], axis=2).mean()),
            "mouth_aperture_pearson": float(np.corrcoef(native, mean)[0, 1]),
        }
        if split == "val":
            order = np.argsort(native)
            samples = [order[int((len(order) - 1) * p)] for p in (0.02, 0.18, 0.34, 0.50, 0.66, 0.82, 0.98)]
            sheet(args.geometry, args.output / "geometry_samples.png", valid, points, samples)
    (args.output / "geometry.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def sheet(cache, output, ids, points, indices):
    size = 160
    canvas = Image.new("RGB", (3 * size, len(indices) * (size + 22) + 24), "#f0f2f5")
    labels = ImageDraw.Draw(canvas)
    for column, label in enumerate(("3DDFA ROI", "NATIVE SHAPE", "MEAN SHAPE")):
        labels.text((4 + column * size, 5), label, fill="#202124")
    for row, index in enumerate(indices):
        key = ids[index]
        with Image.open(cache / f"{key}.jpg") as original:
            tiles = [original.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)]
        tiles.extend(Image.fromarray(cv2.resize(draw(item), (size, size), interpolation=cv2.INTER_AREA))
                     for item in points[index])
        y = 24 + row * (size + 22)
        for column, tile in enumerate(tiles):
            canvas.paste(tile, (column * size, y))
        labels.text((4, y + size + 4), key, fill="#202124")
    canvas.save(output)


if __name__ == "__main__":
    main()
