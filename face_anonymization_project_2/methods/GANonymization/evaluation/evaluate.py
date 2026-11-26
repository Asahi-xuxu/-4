"""Evaluate methods on the same originals using their delivery CSVs."""

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from statistics import mean, median
import sys

import cv2
import numpy as np

from models_eval import Evaluators, FaceError


HERE = Path(__file__).resolve().parent
POSTER_LABELS = ("surprise", "fear", "disgust", "happiness", "sadness", "anger", "neutral")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_table(path, required):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing fields in {path}: {sorted(required - set(reader.fieldnames or []))}")
        rows = {}
        for row in reader:
            pair_id = row["pair_id"]
            if not pair_id or pair_id in rows:
                raise ValueError(f"Missing or duplicate pair_id {pair_id!r} in {path}")
            rows[pair_id] = row
        return rows


def evaluate(args):
    if (HERE / "vendor").is_dir():
        sys.path.insert(0, str(HERE / "vendor"))
    import onnxruntime as ort
    import torch

    # Large per-session thread pools compete on laptop CPUs.
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    paths = {name: Path(path).resolve() for name, path in args.pairs}
    if len(paths) != len(args.pairs):
        raise ValueError("Each method needs a unique name")
    tables = {
        name: read_table(path, {"pair_id", "original_path", "anonymized_path"})
        for name, path in paths.items()
    }
    manifest = read_table(args.manifest, {"pair_id", "sha256"}) if args.manifest else None
    common = sorted(set.intersection(*(set(rows) for rows in tables.values())))
    if manifest is not None and any(set(rows) - manifest.keys() for rows in tables.values()):
        raise ValueError("Pair table contains IDs outside the input manifest")
    if not common:
        raise ValueError("The pair tables have no shared input IDs")
    ids = sorted(random.Random(args.seed).sample(common, args.limit)) if args.limit and args.limit < len(common) else common
    models = Evaluators(args.assets.resolve(), args.models, args.device)
    records = []
    for index, pair_id in enumerate(ids, 1):
        original_result = None
        original_hash = None
        for name, pairs in tables.items():
            pair = pairs[pair_id]
            root = paths[name].parent
            original = (root / pair["original_path"]).resolve()
            anonymous = (root / pair["anonymized_path"]).resolve()
            checksum = digest(original)
            if manifest is not None and checksum != manifest[pair_id]["sha256"]:
                raise ValueError(f"Original does not match manifest for {name}/{pair_id}")
            if original_hash is None:
                original_hash = checksum
                original_result = score(models, original)
            elif checksum != original_hash:
                raise ValueError(f"Methods use different originals for {pair_id}")
            generated = score(models, anonymous)
            record = {
                "method": name, "pair_id": pair_id, "original_path": str(original),
                "anonymized_path": str(anonymous), "original_sha256": checksum,
            }
            for role, result in (("original", original_result), ("anonymized", generated)):
                for field in ("error", "detection_score", "padding_retry"):
                    record[f"{role}_{field}"] = result.get(field, "")
                if "poster" in args.models:
                    record[f"{role}_expression"] = (
                        POSTER_LABELS[result["poster"]] if "poster" in result else ""
                    )
            for model in args.models:
                record[model] = ""
                if model in original_result and model in generated:
                    record[model] = (
                        int(original_result[model] == generated[model]) if model == "poster"
                        else float(np.clip(original_result[model] @ generated[model], -1, 1))
                    )
            records.append(record)
        if index % 10 == 0 or index == len(ids):
            print(f"Evaluated {index}/{len(ids)} shared inputs", flush=True)

    summary = {
        "seed": args.seed, "sampled_inputs": len(ids), "common_delivered_inputs": len(common),
        "manifest_sha256": digest(args.manifest) if manifest is not None else None,
        "pairs_sha256": {name: digest(path) for name, path in paths.items()},
        "device": args.device, "torch_version": torch.__version__, "ort_version": ort.__version__,
        "methods": {},
    }
    common_valid = {
        model: {
            pair_id for pair_id, count in count_valid(records, model).items()
            if count == len(tables)
        }
        for model in args.models
    }
    for name, pairs in tables.items():
        method = [record for record in records if record["method"] == name]
        result = {
            "delivered_pairs": len(pairs),
            "generation_coverage": len(pairs) / len(manifest) if manifest else None,
            "generation_failures": len(manifest) - len(pairs) if manifest else None,
            "original_evaluation_failures": sum(bool(row["original_error"]) for row in method),
            "anonymized_evaluation_failures": sum(bool(row["anonymized_error"]) for row in method),
        }
        for model in args.models:
            values = [row[model] for row in method if row["pair_id"] in common_valid[model]]
            result[model] = {
                "valid_pairs": sum(row[model] != "" for row in method),
                "common_valid_pairs": len(values),
            }
            if values:
                if model == "poster":
                    result[model]["expression_consistency_rate"] = mean(values)
                else:
                    result[model].update(mean_cosine=mean(values), median_cosine=median(values))
        summary["methods"][name] = result

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "pair_results.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def score(models, path):
    try:
        return models.score(path)
    except (OSError, FaceError) as exc:
        return {"error": str(exc)}


def count_valid(records, model):
    counts = {}
    for record in records:
        if record[model] != "":
            pair_id = record["pair_id"]
            counts[pair_id] = counts.get(pair_id, 0) + 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", action="append", nargs=2, required=True, metavar=("METHOD", "CSV"))
    parser.add_argument("--manifest", type=Path, help="Manifest for input checksums and coverage")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=HERE / "models")
    parser.add_argument("--models", nargs="+", choices=["arcface", "adaface", "poster"],
                        default=["arcface", "adaface", "poster"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--seed", type=int, default=20261108)
    parser.add_argument("--limit", type=int, default=50, help="Shared inputs sampled, 0 means all")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be non-negative")
    evaluate(args)


if __name__ == "__main__":
    main()
