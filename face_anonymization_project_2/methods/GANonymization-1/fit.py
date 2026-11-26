"""Train a matched pix2pix variant and save a resumable checkpoint."""

import argparse
import csv
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from geometry import draw, load_fitter, read_image
from identity import ArcFace, normalized_affine
from networks import Generator, PatchGAN, initialize


class FacePairs(Dataset):
    def __init__(self, geometry, split, condition, with_alignment=True, target_masks=None):
        self.root = geometry
        self.condition = condition
        self.with_alignment = with_alignment
        self.target_masks = target_masks
        with (geometry / "samples.csv").open(encoding="utf-8", newline="") as handle:
            self.rows = [row for row in csv.DictReader(handle)
                         if row["split"] == split and row["status"] == "ok"]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        pair_id = row["pair_id"]
        image = read_image(self.root / f"{pair_id}.jpg")
        if self.target_masks is not None:
            path = self.target_masks / f"{pair_id}.png"
            mask = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != image.shape[:2]:
                raise ValueError(f"Invalid training mask: {path}")
            image = image * (mask[..., None] != 0)
        with np.load(self.root / f"{pair_id}.npz", allow_pickle=False) as payload:
            condition = draw(payload["points"][self.condition])
            theta = normalized_affine(payload["arc_transform"]) if self.with_alignment else np.empty(0)
        return condition[None], image.transpose(2, 0, 1), theta, pair_id


def unpack(batch):
    condition, image, theta, ids = batch
    return (condition.cuda(non_blocking=True).float() / 127.5 - 1,
            image.cuda(non_blocking=True).float() / 127.5 - 1,
            theta.cuda(non_blocking=True), ids)


def expression(model, image):
    # Regress the ten standardized 3DDFA expression coefficients from the same ROI.
    return model(F.interpolate(image.float(), (120, 120), mode="bilinear",
                               align_corners=False) * (127.5 / 128))[:, 52:62]


def init_identity_fusion(model):
    with torch.no_grad():
        fusion = model.id_fusion
        fusion.weight[:, :fusion.out_channels, 0, 0].copy_(torch.eye(fusion.out_channels))
        fusion.bias.zero_()


def atomic_checkpoint(path, checkpoint):
    temp = path.with_suffix(".tmp")
    torch.save(checkpoint, temp)
    temp.replace(path)


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    cv2.setNumThreads(0)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    args.out.mkdir(parents=True, exist_ok=True)
    with_identity = args.variant in ("ID", "M3", "M4")
    anonymous = args.variant in ("M3", "M4")
    condition_index = 0 if args.variant == "M1" else 1
    data = FacePairs(args.geometry, "train", condition_index, with_identity, args.target_masks)
    if not len(data):
        raise ValueError("No prepared training samples")
    checkpoint_path = args.out / "latest.pt"
    masks_sha256 = None
    if args.target_masks is not None:
        mask_summary = json.loads((args.target_masks / "summary.json").read_text(encoding="utf-8"))
        if mask_summary["training_images"] != len(data):
            raise ValueError("Mask cache does not match the number of training images")
        masks_sha256 = mask_summary["masks_sha256"]
    config = {"variant": args.variant, "condition": condition_index, "seed": args.seed,
              "width": args.width, "batch": args.batch, "images": len(data),
              "epochs": args.epochs, "lr": args.lr, "image_size": 512,
              "output_head": args.output_head,
              "target_masks_sha256": masks_sha256,
              "reference": str(args.reference) if args.reference else None}
    (args.out / "config.json").write_text(json.dumps(config, indent=2))

    generator = Generator(with_identity, args.width).apply(initialize)
    discriminator = PatchGAN(args.width).apply(initialize)
    if args.output_head != "transpose":
        # Keep the shared generator and discriminator initialization identical.
        with torch.random.fork_rng(devices=[]):
            generator.use_resize_output(include_final_block=args.output_head == "resize-last2")
    start_epoch = 0
    if args.init and not checkpoint_path.exists():
        previous = torch.load(args.init, map_location="cpu", weights_only=True)
        if previous["config"].get("output_head", "transpose") != args.output_head:
            raise ValueError("Initialization checkpoint uses a different output head")
        if args.variant == "ID":
            missing, unexpected = generator.load_state_dict(previous["generator"], strict=False)
            if unexpected or any(not key.startswith("id_") for key in missing):
                raise ValueError(f"Unexpected initialization mismatch: {missing}, {unexpected}")
            init_identity_fusion(generator)
        else:
            generator.load_state_dict(previous["generator"], strict=True)
        discriminator.load_state_dict(previous["discriminator"], strict=True)
    generator.cuda()
    discriminator.cuda()
    opt_g = torch.optim.Adam(generator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    scaler = torch.amp.GradScaler("cuda")
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if state["config"].get("output_head", "transpose") != args.output_head:
            raise ValueError("Cannot resume with a different output head")
        if state["config"].get("target_masks_sha256") != masks_sha256:
            raise ValueError("Cannot resume with different training masks")
        for field in ("variant", "condition", "seed", "width", "batch", "images", "lr"):
            if config[field] != state["config"][field]:
                raise ValueError(f"Cannot resume with a different {field}")
        generator.load_state_dict(state["generator"])
        discriminator.load_state_dict(state["discriminator"])
        opt_g.load_state_dict(state["opt_g"])
        opt_d.load_state_dict(state["opt_d"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"]
        del state
    if start_epoch >= args.epochs:
        return
    arc = ArcFace().cuda() if with_identity else None
    expr = load_fitter().model.eval().cuda().requires_grad_(False) if args.variant == "M4" else None
    if anonymous:
        with np.load(args.reference, allow_pickle=False) as reference:
            target_vector = torch.as_tensor(reference["vector"], device="cuda").reshape(1, 512)
            threshold = float(reference["threshold"])

    started = time.monotonic()
    for epoch in range(start_epoch, args.epochs):
        epoch_seed = torch.Generator().manual_seed(args.seed + epoch)
        loader = DataLoader(data, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                            generator=epoch_seed, pin_memory=True)
        averages = np.zeros(6)
        for step, batch in enumerate(loader, 1):
            condition, real, theta, _ = unpack(batch)
            source = vector = None
            if arc is not None:
                with torch.no_grad():
                    source = arc(real, theta)
                vector = target_vector.expand(len(real), -1) if anonymous else source

            with torch.autocast("cuda", torch.float16):
                fake = generator(condition, vector)
                real_logits = discriminator(condition, real)
                fake_logits = discriminator(condition, fake.detach())
                loss_d = (F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean()) * 0.5
            opt_d.zero_grad(set_to_none=True)
            scaler.scale(loss_d).backward()
            scaler.step(opt_d)

            discriminator.requires_grad_(False)
            with torch.autocast("cuda", torch.float16):
                adversarial = F.softplus(-discriminator(condition, fake)).mean()
            reconstruct = F.l1_loss(fake.float(), real) if not anonymous else fake.new_zeros(())
            target_loss = source_loss = expr_loss = fake.new_zeros(())
            if arc is not None:
                fake_id = arc(fake, theta)
                target_loss = (1 - (fake_id * vector).sum(dim=1)).mean()
                if anonymous:
                    source_loss = F.relu((fake_id * source).sum(dim=1) - threshold).mean()
            if expr is not None:
                with torch.no_grad():
                    real_expression = expression(expr, real)
                expr_loss = F.smooth_l1_loss(expression(expr, fake), real_expression)
            loss_g = (adversarial + 75 * reconstruct + (6 if anonymous else 4) * target_loss
                      + 4 * source_loss + 3 * expr_loss)
            opt_g.zero_grad(set_to_none=True)
            scaler.scale(loss_g).backward()
            scaler.step(opt_g)
            scaler.update()
            discriminator.requires_grad_(True)
            batch_metrics = torch.stack((loss_d, adversarial, reconstruct, target_loss,
                                         source_loss, expr_loss)).detach().cpu().numpy()
            if not np.isfinite(batch_metrics).all():
                raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}, step {step}")
            averages += batch_metrics
            if step % 50 == 0 or step == len(loader):
                print(f"{args.variant} epoch {epoch + 1}/{args.epochs} step {step}/{len(loader)} "
                      f"seconds={time.monotonic() - started:.1f} losses={list((averages / step).round(4))}",
                      flush=True)
        state = {"config": config, "epoch": epoch + 1, "generator": generator.state_dict(),
                 "discriminator": discriminator.state_dict(), "opt_g": opt_g.state_dict(),
                 "opt_d": opt_d.state_dict(), "scaler": scaler.state_dict()}
        atomic_checkpoint(checkpoint_path, state)
        with (args.out / "training.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(zip(
                ("d", "adv", "reconstruction", "id_target", "id_source", "expression"),
                map(float, averages / len(loader)),
            )) | {"epoch": epoch + 1}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["M1", "M2", "ID", "M3", "M4"])
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--output-head", choices=["transpose", "resize", "resize-last2"], default="transpose")
    parser.add_argument("--target-masks", type=Path, help="Binary mask cache for training targets")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--seed", type=int, default=20261108)
    args = parser.parse_args()
    if args.target_masks is not None and args.variant not in ("M1", "M2"):
        parser.error("--target-masks is supported for the M1/M2 reconstruction experiments")
    if args.variant in ("M3", "M4") and args.reference is None:
        parser.error("The anonymous variant needs --reference")
    if args.variant in ("ID", "M3", "M4") and args.init is None:
        parser.error("The identity variant needs --init")
    train(args)


if __name__ == "__main__":
    main()
