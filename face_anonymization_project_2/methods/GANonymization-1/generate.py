"""Generate native-512 anonymized crops and a portable evaluation table."""

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from fit import FacePairs
from geometry import DATA, write_image
from networks import Generator


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    identity = config["variant"] in ("M3", "M4")
    if config["variant"] == "ID":
        raise ValueError("Use an anonymization checkpoint for identity-conditioned inference")
    model = Generator(identity, config["width"])
    output_head = config.get("output_head", "transpose")
    if output_head != "transpose":
        model.use_resize_output(include_final_block=output_head == "resize-last2")
    model.load_state_dict(state["generator"])
    del state
    model.eval().cuda()
    vector = None
    if identity:
        with np.load(args.reference, allow_pickle=False) as ref:
            vector = torch.tensor(ref["vector"], device="cuda").reshape(1, 512)

    data = FacePairs(args.geometry, args.split, config["condition"], with_alignment=False)
    loader = DataLoader(data, batch_size=8, num_workers=1, pin_memory=True)
    crops = args.out / "anonymized"
    crops.mkdir(parents=True, exist_ok=True)
    rows = []
    for conditions, _, _, ids in loader:
        conditions = conditions.cuda(non_blocking=True).float() / 127.5 - 1
        with torch.autocast("cuda", torch.float16):
            pixels = model(conditions, vector.expand(len(ids), -1) if identity else None)
        finite = torch.isfinite(pixels).flatten(1).all(dim=1).tolist()
        images = (pixels.float().add(1).mul(127.5).round().clamp(0, 255)
                  .byte().permute(0, 2, 3, 1).cpu().numpy())
        for key, image, valid in zip(ids, images, finite):
            if not valid:
                print(f"{key}: non-finite model output")
                continue
            path = crops / f"{key}.png"
            write_image(path, image)
            rows.append({"pair_id": key,
                         "original_path": os.path.relpath(DATA / "images" / f"{key}.jpg", args.out),
                         "anonymized_path": os.path.relpath(path, args.out)})
    with (args.out / "pairs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pair_id", "original_path", "anonymized_path"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{config['variant']}: delivered {len(rows)}/{len(data)} valid geometry inputs")


if __name__ == "__main__":
    main()
