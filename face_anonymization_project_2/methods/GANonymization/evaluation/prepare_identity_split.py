"""Verify CelebA-HQ source names and produce an identity-disjoint split."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random

from evaluate import digest, read_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--hq-map", type=Path, required=True)
    parser.add_argument("--identities", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261108)
    args = parser.parse_args()

    rows = read_table(args.manifest, {"pair_id", "source_image_path"})
    sources = {pair_id: Path(row["source_image_path"]).name for pair_id, row in rows.items()}
    mapping = [line.split() for line in args.hq_map.read_text(encoding="utf-8-sig").splitlines()]
    file_column = mapping[0].index("orig_file")
    official_names = {row[file_column] for row in mapping[1:]}
    if len(sources) != 30_000 or len(set(sources.values())) != len(sources):
        raise ValueError("Expected 30,000 unique source filenames in the local manifest")
    if len(mapping) != 30_001 or len(official_names) != 30_000:
        raise ValueError("The CelebA-HQ mapping does not contain 30,000 unique filenames")
    if set(sources.values()) != official_names:
        raise ValueError("Local source filenames differ from the CelebA-HQ mapping")

    with args.identities.open("rb") as handle:
        annotation_md5 = hashlib.file_digest(handle, "md5").hexdigest()
    if annotation_md5 != "32bd1bd63d3c78cd57e08160ec5ed1e2":
        raise ValueError("CelebA identity annotation does not match torchvision's checksum")
    identities = dict(line.split() for line in args.identities.read_text().splitlines())
    by_pair = {pair_id: identities[source] for pair_id, source in sources.items()}
    unique_ids = sorted(set(by_pair.values()))
    random.Random(args.seed).shuffle(unique_ids)
    train_end = int(0.8 * len(unique_ids))
    val_end = int(0.9 * len(unique_ids))
    split_by_id = {}
    for split, members in (
        ("train", unique_ids[:train_end]), ("val", unique_ids[train_end:val_end]),
        ("test", unique_ids[val_end:]),
    ):
        split_by_id.update(dict.fromkeys(members, split))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pair_id", "celeba_filename", "identity_id", "split"])
        for pair_id, source in sources.items():
            identity = by_pair[pair_id]
            writer.writerow([pair_id, source, identity, split_by_id[identity]])

    summary = {
        "seed": args.seed,
        "manifest_sha256": digest(args.manifest),
        "hq_map_sha256": digest(args.hq_map),
        "annotation_md5": annotation_md5,
        "output_sha256": digest(args.output),
        "identities": dict(Counter(split_by_id.values())),
        "images": dict(Counter(split_by_id[identity] for identity in by_pair.values())),
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
