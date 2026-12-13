"""Portable run manifests and atomic artifact publication."""

import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import sleep


PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parents[1]
SEED = 42
BATCH = 12
SIZE = 512
THRESHOLD = 0.2369057685136795
PHOTO = ("photorealistic candid portrait photograph of a human face, natural skin texture and pores, "
         "anatomically plausible eyes, lips and teeth, consistent lighting, natural facial expression")
NEGATIVE = ("cartoon, anime, illustration, sculpture, statue, wax figure, plastic skin, face paint, "
            "cracked skin, metallic skin, distorted eyes, malformed teeth, missing eyes, blurry face, "
            "colored outlines, landmark lines")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def retry_file(action):
    for attempt in range(8):
        try:
            return action()
        except PermissionError:
            if attempt == 7:
                raise
            sleep(.1 * (attempt + 1))


def read(path):
    return json.loads(retry_file(lambda: Path(path).read_text(encoding="utf-8-sig")))


def write_artifact(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as stream:
        pending = Path(stream.name)
    try:
        writer(pending)
        retry_file(lambda: pending.replace(path))
    finally:
        pending.unlink(missing_ok=True)


def write(path, value):
    write_artifact(path, lambda pending: pending.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"))


def save_png(path, image):
    write_artifact(path, lambda pending: image.save(pending, format="PNG", compress_level=2))


def resolve(root, path):
    return (root / path).resolve()


def verified(path, digest=None):
    if not path.is_file():
        raise FileNotFoundError(path)
    if digest is not None and retry_file(lambda: sha(path)) != digest:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return path


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", value):
        raise ValueError(f"Invalid sample identifier {value!r}")
    return value


def open_png(path, mode):
    from PIL import Image

    with Image.open(path) as image:
        if image.size != (SIZE, SIZE):
            raise ValueError(f"Expected a {SIZE}×{SIZE} canvas at {path}")
        return image.convert(mode)


def config_path(config, key):
    if not config.get(key):
        raise ValueError(f"Set {key} in the local configuration")
    return resolve(config["_root"], config[key])


def join_slots(prepared, outputs, kind):
    keys = [row["sample"] for row in prepared]
    by_sample = {row["sample"]: row for row in outputs}
    if len(keys) != len(set(keys)) or len(outputs) != len(by_sample) or set(keys) != set(by_sample):
        raise ValueError(f"{kind} does not contain exactly one record per prepared sample")
    return by_sample
