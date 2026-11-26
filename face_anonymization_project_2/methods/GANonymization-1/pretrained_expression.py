"""Fine-tune only the last B1 decoder block and RGB head for expression."""

import argparse
import csv
import json
import os
from pathlib import Path
import random
import sys

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from fit import atomic_checkpoint, expression
from geometry import DATA, SIZE, load_detector, load_fitter, read_image, write_image
from prepare_pretrained import BASELINE, DELIVERY, read_csv


def load_generator():
    sys.path.insert(0, str(BASELINE / "src"))
    from pipeline import generator

    net = generator()
    checkpoint = torch.load(BASELINE / "checkpoints/GANonymization_25.ckpt",
                            map_location="cpu", weights_only=True)
    state = {key.removeprefix("generator."): value
             for key, value in checkpoint["state_dict"].items() if key.startswith("generator.")}
    net.load_state_dict(state, strict=True)
    return net.eval().cuda()


class Samples(Dataset):
    def __init__(self, cache, split, roi=None):
        self.cache = cache
        self.rows = [row for row in read_csv(cache / "samples.csv") if row["split"] == split]
        self.roi = roi

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        key = self.rows[index]["pair_id"]
        points = read_image(self.cache / "conditions" / f"{key}.png").transpose(2, 0, 1)
        if self.roi is None:
            return key, points
        original = read_image(self.cache / "aligned" / f"{key}.png").transpose(2, 0, 1)
        teacher = read_image(DELIVERY / "anonymized" / f"{key}.png")[:, :, ::-1].transpose(2, 0, 1).copy()
        return key, points, original, teacher, self.roi[key]


def as_input(batch):
    return batch.cuda(non_blocking=True).float() / 127.5 - 1


def roi_expression(model, image, affine):
    grid = F.affine_grid(affine, (len(image), 3, 120, 120), align_corners=False)
    roi = F.grid_sample((image.float() + 1) * 0.5, grid, align_corners=False) * 2 - 1
    return expression(model, roi)


def crop_transforms(cache, train):
    detector = load_detector()
    from utils.functions import parse_roi_box_from_bbox

    matrices = {}
    for row in train.rows:
        key = row["pair_id"]
        image = read_image(cache / "aligned" / f"{key}.png")
        boxes, _ = detector.detect(image)
        if not len(boxes):
            continue
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        x0, y0, x1, y1 = np.rint(parse_roi_box_from_bbox(boxes[int(area.argmax())]))
        matrices[key] = np.array(
            [[(x1 - x0) / SIZE, 0, (x0 + x1) / SIZE - 1],
             [0, (y1 - y0) / SIZE, (y0 + y1) / SIZE - 1]], dtype=np.float32
        )
    return matrices


@torch.inference_mode()
def reproduce(net, cache):
    # Prefer validation IDs for replay so the inference cohort is also checked.
    replay = Samples(cache, "val")
    checks = []
    for index in np.linspace(0, len(replay) - 1, 10, dtype=int):
        key, points = replay[index]
        fake = net(as_input(torch.from_numpy(points[None])))
        rgb = (fake[0].cpu().clamp(-1, 1).add(1).div(2).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        expected = read_image(DELIVERY / "anonymized" / f"{key}.png")[:, :, ::-1]
        delta = np.abs(rgb.astype(np.int16) - expected.astype(np.int16))
        checks.append({"pair_id": key, "pixel_mae": float(delta.mean()), "exact": bool(not delta.any())})
    if max(item["pixel_mae"] for item in checks) > 0.1:
        raise ValueError(f"B1 preprocessing did not reproduce the delivered images: {checks}")
    return checks


def train(args, net):
    args.out.mkdir(parents=True, exist_ok=True)
    checks = reproduce(net, args.cache)
    (args.out / "baseline_replay.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(f"B1 replay: worst mean pixel error {max(item['pixel_mae'] for item in checks):.5f}/255 "
          f"across {len(checks)} outputs.", flush=True)
    net.requires_grad_(False)
    net.up7.requires_grad_(True)
    net.final.requires_grad_(True)
    # Keep eval mode so dropout stays disabled in both training and inference.
    fitter = load_fitter().model.eval().cuda().requires_grad_(False)
    data = Samples(args.cache, "train")
    data.roi = crop_transforms(args.cache, data)
    attempted = len(data)
    data.rows = [row for row in data.rows if row["pair_id"] in data.roi]
    if len(data) < 0.9 * attempted:
        raise ValueError("Too many expression crops could not be detected")
    print(f"Expression crops: {len(data)}/{attempted}", flush=True)
    trainable = [parameter for parameter in net.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=args.lr)
    scaler = torch.amp.GradScaler("cuda")
    config = {
        "epochs": args.epochs, "seed": args.seed, "learning_rate": args.lr, "batch_size": 2,
        "teacher_weight": args.teacher_weight, "training_attempted": attempted,
        "training_images": len(data), "trainable_parameters": sum(p.numel() for p in trainable),
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for epoch in range(args.epochs):
        loader = DataLoader(data, batch_size=2, shuffle=True, pin_memory=True,
                            generator=torch.Generator().manual_seed(args.seed + epoch))
        totals = np.zeros(2)
        for step, (_, condition, original, teacher, affine) in enumerate(loader, 1):
            condition, original, teacher = (as_input(item) for item in (condition, original, teacher))
            affine = affine.cuda(non_blocking=True)
            with torch.no_grad():
                source_expression = roi_expression(fitter, original, affine)
            with torch.autocast("cuda", torch.float16):
                generated = net(condition)
            generated_expression = roi_expression(fitter, generated[:, [2, 1, 0]], affine)
            loss_expr = F.smooth_l1_loss(generated_expression, source_expression)
            loss_anchor = F.l1_loss(generated.float(), teacher)
            loss = loss_expr + args.teacher_weight * loss_anchor
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite expression fine-tuning loss")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            totals += [loss_expr.detach().item(), loss_anchor.detach().item()]
            if step % 40 == 0 or step == len(loader):
                print(f"Epoch {epoch+1}/{args.epochs} step {step}/{len(loader)} "
                      f"expression, anchor: {(totals / step).round(5).tolist()}", flush=True)
        checkpoint = {key: value for key, value in net.state_dict().items()
                      if key.startswith(("up7.", "final."))}
        atomic_checkpoint(args.out / "decoder.pt", {"state": checkpoint, "epoch": epoch + 1})


@torch.inference_mode()
def generate(args, net):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["state"]
    missing, unexpected = net.load_state_dict(state, strict=False)
    if unexpected or any(key.startswith(("up7.", "final.")) for key in missing):
        raise ValueError("Fine-tuned decoder checkpoint is incompatible")
    dest = args.out / "anonymized"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for keys, points in DataLoader(Samples(args.cache, "val"), batch_size=4, pin_memory=True):
        rgb = net(as_input(points)).cpu().clamp(-1, 1).add(1).div(2)
        images = (rgb.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
        for key, image in zip(keys, images):
            path = dest / f"{key}.png"
            write_image(path, image[:, :, ::-1])
            rows.append((key, os.path.relpath(DATA / "images" / f"{key}.jpg", args.out),
                         os.path.relpath(path, args.out)))
    with (args.out / "pairs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("pair_id", "original_path", "anonymized_path"))
        writer.writerows(rows)
    print(f"Generated {len(rows)} validation images.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "generate"])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.00001)
    parser.add_argument("--teacher-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261108)
    args = parser.parse_args()
    if args.mode == "generate" and not args.checkpoint:
        parser.error("Generation requires --checkpoint")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    net = load_generator()
    if args.mode == "train":
        train(args, net)
    else:
        generate(args, net)


if __name__ == "__main__":
    main()
