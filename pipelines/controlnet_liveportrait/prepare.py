"""Prepare the EXIF-corrected 512 canvas, binary target mask and A2 controls."""

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

from .common import SIZE, read, resolve, safe_id, save_png, sha, verified, write


RADIUS = tuple((x, y) for x in range(-3, 4) for y in range(-3, 4) if x*x + y*y <= 9)


def face_mask(landmarks, size=SIZE):
    left_eye = landmarks[36:42].mean(axis=0)
    right_eye = landmarks[42:48].mean(axis=0)
    eye_line = right_eye - left_eye
    length = np.linalg.norm(eye_line)
    if length <= 0:
        raise ValueError("Coincident eye landmarks")
    forward = eye_line / length
    frame = np.stack([forward, [-forward[1], forward[0]]], axis=1)
    rotated = landmarks @ frame
    left, top = rotated.min(axis=0)
    right, bottom = rotated.max(axis=0)
    width, height = right-left, bottom-top
    if not np.isfinite(rotated).all() or min(width, height) < 16:
        raise ValueError("Invalid landmarks for the face mask")
    low = np.array([left-.16*width, top-.42*height])
    high = np.array([right+.16*width, bottom+.16*height])
    center, radii = (high+low)/2, (high-low)/2
    angle = np.linspace(0, 2*np.pi, 128, endpoint=False)
    oval_points = (center + np.stack([np.cos(angle), np.sin(angle)], axis=1)*radii) @ frame.T
    oval = Image.new("L", (size, size))
    ImageDraw.Draw(oval).polygon([tuple(point) for point in oval_points], fill=255)
    hull = Image.new("L", oval.size)
    outline = np.concatenate([landmarks[:17], landmarks[17:27][::-1]])
    ImageDraw.Draw(hull).polygon([tuple(point) for point in outline], fill=255)
    padding = max(2, round(width*.025))
    return ImageChops.lighter(oval, hull.filter(ImageFilter.MaxFilter(2*padding+1)))


def controls(points, mask_image):
    mask = np.asarray(mask_image) == 255
    if not mask.any() or mask.all():
        raise ValueError("Expected both painted and context pixels")
    eyes = np.stack([points[36:42].mean(0), points[42:48].mean(0)])
    pivot = eyes.mean(0)
    desired = 128 / float(np.linalg.norm(eyes[0]-eyes[1]))

    def covered(positions, pad):
        windows = positions.astype(int)[:, None, :] + np.array(RADIUS if pad else [(0, 0)])
        within = ((windows >= 0) & (windows < SIZE)).all(axis=2)
        x, y = np.clip(windows, 0, SIZE-1).transpose(2, 0, 1)
        return (within & mask[y, x]).all(axis=1)

    used = desired
    chosen = pivot + (points-pivot)*desired
    if not covered(chosen, True).all():
        best = -1
        for scale in np.linspace(desired, 1, 2049):
            candidate = pivot + (points-pivot)*scale
            inside = int(covered(candidate, True).sum())
            if inside > best:
                best, used, chosen = inside, float(scale), candidate
            if inside == 68:
                break
        if not covered(chosen, False).all():
            raise ValueError("No permissible A2 control within the original face mask")
    canvas = np.zeros((SIZE, SIZE), np.uint8)
    for x, y in chosen:
        if 0 <= x < SIZE and 0 <= y < SIZE:
            for dx, dy in RADIUS:
                a, b = int(x)+dx, int(y)+dy
                if 0 <= a < SIZE and 0 <= b < SIZE:
                    canvas[b, a] = 255
    return Image.fromarray(canvas).convert("RGB"), {
        "requested_scale": desired, "used_scale": used, "padded_control_points": int(covered(chosen, True).sum())}


def load_fan(config):
    import face_alignment
    import torch

    device = config.get("fan_device", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for FAN; configure fan_device or supply FAN checkpoints")
    if config.get("torch_hub"):
        torch.hub.set_dir(str(resolve(config["_root"], config["torch_hub"])))
    from pathlib import Path
    for name in ("2DFAN4-11f355bf06.pth.tar", "s3fd-619a316812.pth"):
        verified(Path(torch.hub.get_dir()) / "checkpoints" / name)
    return face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D,
        network_size=face_alignment.NetworkSize.LARGE, device=device, flip_input=False,
        face_detector="sfd", verbose=False, compile=False)


def prepare(config, run, manifest):
    supplied = read(manifest)
    ids = [safe_id(row["sample"]) for row in supplied]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Provide a nonempty manifest with distinct sample IDs")
    lock = {"input_manifest_sha256": sha(manifest), "fan_device": config.get("fan_device", "cuda")}
    record = run / "prepare_contract.json"
    if record.exists() and read(record) != lock:
        raise ValueError("Input manifest or FAN configuration changed; use a fresh run directory")
    write(record, lock)
    output = []
    fan = None
    for item in supplied:
        sample = item["sample"]
        checkpoint = run / "prepared" / sample / "record.json"
        if checkpoint.is_file():
            row = read(checkpoint)
            for key, path in row.get("paths", {}).items():
                verified(run/path, row["hashes"][key])
            output.append(row)
            continue
        source = verified(resolve(manifest.parent, item["source"]), item.get("source_sha256"))
        row = {"sample": sample, "identity": item.get("identity"), "source_sha256": sha(source)}
        geometry = item.get("geometry")
        if geometry:
            raw_path = verified(resolve(manifest.parent, geometry), item.get("geometry_sha256"))
            with np.load(raw_path, allow_pickle=False) as stored:
                raw = np.asarray(stored["raw"], dtype=float)
        else:
            if fan is None:
                fan = load_fan(config)
            raw = None
        try:
            with Image.open(source) as original:
                image = ImageOps.exif_transpose(original).convert("RGB")
            if raw is None:
                findings = fan.get_landmarks(np.asarray(image))
                if not findings:
                    raise ValueError("FAN found no face")
                raw = np.asarray(findings[0], dtype=float)
            if raw.shape != (68, 2) or not np.isfinite(raw).all():
                raise ValueError("FAN geometry must contain 68 finite XY points")
            points = raw * (SIZE/np.array(image.size))
            mask = face_mask(points)
            control, details = controls(points, mask)
            inputs = {"source": image.resize((SIZE, SIZE), Image.Resampling.LANCZOS),
                      "mask": mask, "control": control}
        except (ValueError, Image.UnidentifiedImageError) as error:
            row.update(status="prepare_failed", error=str(error))
        else:
            paths = {name: checkpoint.parent / (name+".png") for name in inputs}
            for name, payload in inputs.items():
                save_png(paths[name], payload)
            row.update(status="ready", paths={name: path.relative_to(run).as_posix() for name,path in paths.items()},
                       hashes={name: sha(path) for name,path in paths.items()}, control=details)
        write(checkpoint, row)
        output.append(row)
    write(run / "prepared.json", output)
    return output
