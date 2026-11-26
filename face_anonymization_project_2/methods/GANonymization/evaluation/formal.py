"""Calibrate AdaFace and evaluate delivered methods on a held-out identity split."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sqlite3
import sys

import cv2
import numpy as np

from evaluate import HERE, POSTER_LABELS, digest, read_table, score
from models_eval import Evaluators


def cached_scores(db, evaluator, items, label):
    results = {}
    for index, (pair_id, path) in enumerate(items.items(), 1):
        try:
            stat = path.stat()
            key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
        except OSError:
            results[pair_id] = {"error": f"Missing file: {path}"}
            continue
        row = db.execute(
            "select vector, expression, error from scores where path=? and size=? and mtime=?",
            key,
        ).fetchone()
        if row is None:
            output = score(evaluator, path)
            vector = output.get("adaface")
            row = (vector.astype("<f4").tobytes() if vector is not None else None,
                   output.get("poster"), output.get("error"))
            db.execute("insert or replace into scores values (?, ?, ?, ?, ?, ?)", (*key, *row))
        vector, expression, error = row
        results[pair_id] = (
            {"error": error} if error else
            {"vector": np.frombuffer(vector, dtype="<f4"), "expression": expression}
        )
        if index % 50 == 0 or index == len(items):
            db.commit()
        if index % 250 == 0 or index == len(items):
            print(f"{label}: {index}/{len(items)}", flush=True)
    db.commit()
    return results


def calibrate(originals, split, far):
    ids = [key for key, result in originals.items() if "vector" in result]
    vectors = np.stack([originals[key]["vector"] for key in ids])
    labels = np.array([split[key]["identity_id"] for key in ids])
    row, col = np.triu_indices(len(ids), 1)
    same = labels[row] == labels[col]
    similarity = (vectors @ vectors.T)[row, col]
    negative = np.sort(similarity[~same])
    positive = similarity[same]
    if not len(negative) or not len(positive):
        raise ValueError("Validation requires both genuine and impostor pairs")
    allowed = int(far * len(negative))
    threshold = float(np.nextafter(negative[-allowed - 1], np.float32(np.inf)))
    return {
        "threshold": threshold, "target_far": far,
        "measured_far": float(np.mean(negative >= threshold)),
        "genuine_acceptance": float(np.mean(positive >= threshold)),
        "positive_pairs": int(len(positive)), "negative_pairs": int(len(negative)),
        "valid_images": len(ids), "attempted_images": len(originals),
    }


def gallery_for(originals, split):
    gallery = {}
    for key in sorted(originals):
        identity = split[key]["identity_id"]
        if "vector" in originals[key] and identity not in gallery:
            gallery[identity] = key
    vectors = np.stack([originals[key]["vector"] for key in gallery.values()])
    return gallery, vectors


def report(test, split, originals, generated, threshold, target=None):
    gallery, vectors = gallery_for(originals, split)
    gallery_labels = list(gallery)
    valid = {
        name: {key for key in outputs if "vector" in outputs[key] and "vector" in originals[key]}
        for name, outputs in generated.items()
    }
    shared = sorted(set.intersection(*valid.values()))
    details = []
    methods = {}
    for name, outputs in generated.items():
        count_by_expression = Counter()
        match_by_expression = Counter()
        cosine_values, target_values = [], []
        accepted, correct_rank, rank_count, original_correct_rank = 0, 0, 0, 0
        for key in shared:
            orig, anon = originals[key], outputs[key]
            identity = split[key]["identity_id"]
            cos = float(orig["vector"] @ anon["vector"])
            cosine_values.append(cos)
            if target is not None:
                target_values.append(float(target @ anon["vector"]))
            matched = orig["expression"] == anon["expression"]
            label = POSTER_LABELS[orig["expression"]]
            count_by_expression[label] += 1
            match_by_expression[label] += matched
            accepted += cos >= threshold
            rank_hit = ""
            if gallery[identity] != key:
                rank_hit = gallery_labels[int((vectors @ anon["vector"]).argmax())] == identity
                orig_hit = gallery_labels[int((vectors @ orig["vector"]).argmax())] == identity
                correct_rank += rank_hit
                original_correct_rank += orig_hit
                rank_count += 1
            details.append({
                "method": name, "pair_id": key, "identity_id": identity,
                "adaface_cosine": cos, "same_identity": int(cos >= threshold), "rank1": rank_hit,
                "original_expression": label,
                "anonymized_expression": POSTER_LABELS[anon["expression"]],
                "expression_consistent": int(matched),
            })
        methods[name] = {
            "delivered": len(outputs), "test_inputs": len(test), "coverage": len(outputs) / len(test),
            "valid": len(valid[name]), "common_valid": len(shared),
            "anonymized_evaluation_failures": sum("error" in row for row in outputs.values()),
            "evaluation_coverage": len(valid[name]) / len(test),
            "same_identity_acceptance": accepted / len(shared) if shared else None,
            "mean_source_cosine": float(np.mean(cosine_values)) if cosine_values else None,
            "mean_target_cosine": float(np.mean(target_values)) if target_values else None,
            "rank1": correct_rank / rank_count if rank_count else None,
            "original_rank1": original_correct_rank / rank_count if rank_count else None,
            "rank1_probes": rank_count,
            "expression_consistency": sum(match_by_expression.values()) / len(shared) if shared else None,
            "non_happy_expression_consistency": (
                (sum(match_by_expression.values()) - match_by_expression["happiness"])
                / (len(shared) - count_by_expression["happiness"])
                if len(shared) > count_by_expression["happiness"] else None
            ),
            "macro_expression_consistency": (
                float(np.mean([match_by_expression[label] / count
                               for label, count in count_by_expression.items()]))
                if count_by_expression else None
            ),
            "by_expression": {
                label: {"consistent": match_by_expression[label], "n": count,
                        "rate": match_by_expression[label] / count}
                for label, count in sorted(count_by_expression.items())
            },
        }
    return methods, details, len(gallery)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--pairs", action="append", nargs=2, required=True, metavar=("METHOD", "CSV"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--test-subset", type=Path, help="CSV with pair_id, split for a fixed probe subset")
    parser.add_argument("--probe-split", choices=["val", "test"], default="test")
    parser.add_argument("--target", type=Path, help="Reference image used by identity-conditioned methods")
    parser.add_argument("--detector-device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--far", type=float, default=0.01)
    args = parser.parse_args()
    if not 0 < args.far < 1:
        parser.error("--far must be between 0 and 1")
    sys.path.insert(0, str(HERE / "vendor"))
    if args.detector_device == "cuda":
        sys.path.insert(0, str(HERE / "vendor_cuda"))
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    manifest_path = args.dataset / "manifest.csv"
    split_path = args.dataset / "identity_split.csv"
    manifest = read_table(manifest_path, {"pair_id", "original_path", "sha256"})
    split = read_table(split_path, {"pair_id", "identity_id", "split"})
    if set(split) != set(manifest):
        raise ValueError("Identity split and input manifest contain different IDs")
    validation = [key for key in manifest if split[key]["split"] == "val"]
    gallery_inputs = [key for key in manifest if split[key]["split"] == args.probe_split]
    test = gallery_inputs
    if args.test_subset:
        selected = read_table(args.test_subset, {"pair_id", "split"})
        requested = {key for key, row in selected.items() if row["split"] == args.probe_split}
        if not requested or requested - set(gallery_inputs):
            raise ValueError("The requested subset must contain IDs from the selected split")
        test = [key for key in gallery_inputs if key in requested]
    output_paths = {}
    pair_digests = {}
    for name, pairs in args.pairs:
        if name in output_paths:
            raise ValueError(f"Repeated method name: {name}")
        pairs = Path(pairs).resolve()
        table = read_table(pairs, {"pair_id", "original_path", "anonymized_path"})
        output_paths[name] = {}
        pair_digests[name] = digest(pairs)
        for key in test:
            if key not in table:
                continue
            row = table[key]
            if digest(pairs.parent / row["original_path"]) != manifest[key]["sha256"]:
                raise ValueError(f"Original file mismatch in {name}/{key}")
            output_paths[name][key] = pairs.parent / row["anonymized_path"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    evaluator = Evaluators(HERE / "models", ["adaface", "poster"], "cuda", args.detector_device)
    with sqlite3.connect(args.cache) as db:
        db.execute(
            "create table if not exists scores (path text primary key, size integer, "
            "mtime integer, vector blob, expression integer, error text)"
        )
        valid_scores = cached_scores(
            db, evaluator, {key: args.dataset / manifest[key]["original_path"] for key in validation},
            "validation originals",
        )
        calibration = calibrate(valid_scores, split, args.far)
        (args.output_dir / "calibration.json").write_text(json.dumps(calibration, indent=2))
        print(json.dumps(calibration), flush=True)
        originals = cached_scores(
            db, evaluator, {key: args.dataset / manifest[key]["original_path"] for key in gallery_inputs},
            f"{args.probe_split} originals",
        )
        generated = {
            name: cached_scores(db, evaluator, items, name) for name, items in output_paths.items()
        }
        target = None
        if args.target:
            target = cached_scores(db, evaluator, {"target": args.target}, "target reference")["target"]
            if "error" in target:
                raise ValueError(f"Reference face could not be scored: {target['error']}")
            target = target["vector"]
    methods, details, gallery_size = report(test, split, originals, generated, calibration["threshold"], target)
    target_check = None
    if target is not None:
        _, gallery_vectors = gallery_for(originals, split)
        target_similarities = gallery_vectors @ target
        target_check = {
            "gallery_max_cosine": float(target_similarities.max()),
            "gallery_above_pair_threshold": int(np.sum(target_similarities >= calibration["threshold"])),
        }
    summary = {
        "calibration": calibration, "identity_split_sha256": digest(split_path),
        "pairs_sha256": pair_digests, "gallery_identities": gallery_size, "methods": methods,
        "test_subset_sha256": digest(args.test_subset) if args.test_subset else None,
        "target_sha256": digest(args.target) if args.target else None,
        "target_gallery_check": target_check,
        "probe_split": args.probe_split,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if details:
        with (args.output_dir / "pair_results.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(details[0]))
            writer.writeheader()
            writer.writerows(details)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
