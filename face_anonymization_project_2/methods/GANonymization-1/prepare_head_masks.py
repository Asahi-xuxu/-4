"""Cache binary B0 head masks in the existing 3DDFA crop coordinates."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from geometry import ROOT, SIZE, read_image, write_image


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    baseline = ROOT.parent / "GANonymization"
    checkpoint = baseline / "checkpoints" / "head_segmentation.ckpt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    sys.path.insert(0, str(baseline / "upstream-head-segmentation"))
    from head_segmentation import HumanHeadSegmentationPipeline

    torch.set_num_threads(2)
    segmenter = HumanHeadSegmentationPipeline(model_path=str(checkpoint), device=torch.device("cuda"))
    with (args.geometry / "samples.csv").open(encoding="utf-8", newline="") as handle:
        ids = [row["pair_id"] for row in csv.DictReader(handle)
               if row["split"] == "train" and row["status"] == "ok"]
    if not ids:
        raise ValueError("No training crops")
    args.out.mkdir(parents=True, exist_ok=True)
    fractions = []
    masks_digest = hashlib.sha256()
    for index, pair_id in enumerate(ids, 1):
        image = read_image(args.geometry / f"{pair_id}.jpg")
        mask = segmenter.predict(image)
        if mask.shape != (SIZE, SIZE) or not np.all((mask == 0) | (mask == 1)) or not mask.any():
            raise ValueError(f"Invalid head mask for {pair_id}")
        fractions.append(float(mask.mean()))
        masks_digest.update(pair_id.encode("ascii"))
        masks_digest.update(mask.tobytes())
        path = args.out / f"{pair_id}.png"
        temporary = path.with_suffix(".tmp.png")
        write_image(temporary, mask * 255)
        temporary.replace(path)
        if index % 200 == 0 or index == len(ids):
            print(f"Head masks: {index}/{len(ids)}", flush=True)
    with checkpoint.open("rb") as handle:
        checkpoint_digest = hashlib.file_digest(handle, "sha256").hexdigest()
    summary = {
        "training_images": len(ids),
        "checkpoint_sha256": checkpoint_digest,
        "masks_sha256": masks_digest.hexdigest(),
        "head_fraction": dict(zip(
            ("min", "p05", "median", "p95", "max"),
            np.quantile(fractions, (0, 0.05, 0.5, 0.95, 1)).tolist(),
        )),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
