"""Measure periodic pixel residuals and save matched validation examples."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from geometry import read_image


def phase_energy(image, period):
    crop = image[64:448, 64:448].astype(np.float32)
    residual = crop - cv2.GaussianBlur(crop, (0, 0), sigmaX=period / 2)
    tiles = residual.reshape(6, 64, 6, 64, 3).transpose(0, 2, 1, 3, 4)
    phases = tiles.reshape(6, 6, 64 // period, period, 64 // period, period, 3)
    phase_mean = phases.mean(axis=(2, 4))
    phase_mean -= phase_mean.mean(axis=(2, 3), keepdims=True)
    return float(np.sqrt(np.mean(phase_mean ** 2)))


def read_pairs(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return {row["pair_id"]: path.parent / row["anonymized_path"] for row in csv.DictReader(handle)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--old-label", default="M1 TRANSPOSE")
    parser.add_argument("--new-label", default="M1 RESIZE + CONV")
    args = parser.parse_args()
    old, new = read_pairs(args.old), read_pairs(args.new)
    ids = sorted(old.keys() & new.keys())
    if not ids:
        raise ValueError("No matched outputs to compare")
    results = []
    for key in ids:
        before, after = read_image(old[key]), read_image(new[key])
        results.append([[phase_energy(image, period) for period in (2, 4)]
                        for image in (before, after)])
    energy = np.array(results)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {
        "images": len(ids),
        "metric": "RMS of tile-wise periodic high-pass residual in 8-bit RGB levels",
        "median_old": dict(zip(("period_2", "period_4"), np.median(energy[:, 0], axis=0).tolist())),
        "median_new": dict(zip(("period_2", "period_4"), np.median(energy[:, 1], axis=0).tolist())),
        "fraction_lower": dict(zip(
            ("period_2", "period_4"), (energy[:, 1] < energy[:, 0]).mean(axis=0).tolist()
        )),
    }
    (args.out / "grid_diagnostic.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    edge, row_height = 196, 220
    picks = [ids[index] for index in np.linspace(0, len(ids) - 1, 6, dtype=int)]
    canvas = Image.new("RGB", (edge * 3, 24 + row_height * len(picks)), "#f1f3f5")
    draw = ImageDraw.Draw(canvas)
    for column, title in enumerate(("ORIGINAL CROP", args.old_label, args.new_label)):
        draw.text((4 + edge * column, 5), title, fill="#202124")
    for row, key in enumerate(picks):
        y = 24 + row * row_height
        for column, path in enumerate((args.geometry / f"{key}.jpg", old[key], new[key])):
            with Image.open(path) as source:
                canvas.paste(source.convert("RGB").resize((edge, edge), Image.Resampling.LANCZOS),
                             (column * edge, y))
        draw.text((4, y + edge + 3), key, fill="#202124")
    canvas.save(args.out / "quality_ab.png")


if __name__ == "__main__":
    main()
