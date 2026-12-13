"""Checksums for the public pipeline's externally supplied dependencies."""

from .common import PACKAGE, config_path, read, verified


def contract():
    return read(PACKAGE/"model_assets.json")


def check_assets(config, stage):
    manifest = contract()
    scopes = {"generate": "generation", "identity": "identity"}
    if stage in scopes:
        for item in manifest["assets"]:
            if item["scope"] == scopes[stage]:
                verified(config_path(config, item["root"])/item["relative_path"], item["sha256"])
    elif stage == "repair":
        source = config_path(config, "liveportrait_source")
        for file, digest in manifest["liveportrait"]["source_files"].items():
            verified(source/file, digest)
        root = config_path(config, "liveportrait_weights")
        for file, digest in manifest["liveportrait"]["weights"].items():
            verified(root/file, digest)
    elif stage == "expression":
        model_dir = config_path(config, "fer_weights")
        for item in manifest["fer"]["members"].values():
            verified(model_dir/item["file"], item["sha256"])
    else:
        raise ValueError(f"Unknown asset group {stage}")
