"""Review paired original, B1, and fine-tuned outputs on fixed validation IDs."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw

from geometry import read_image
from prepare_pretrained import DELIVERY, read_csv
from quality_ab import read_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--fine-tuned", type=Path, required=True)
    args = parser.parse_args()
    by_method = defaultdict(dict)
    for row in read_csv(args.evaluation / "pair_results.csv"):
        by_method[row["method"]][row["pair_id"]] = row
    paired = sorted(by_method["B1"].keys() & by_method["expression"].keys())
    fine = read_pairs(args.fine_tuned)
    groups = defaultdict(list)
    pixel_changes = []
    transitions = Counter()
    for key in paired:
        before, after = by_method["B1"][key], by_method["expression"][key]
        groups[before["original_expression"]].append(key)
        first = read_image(DELIVERY / "anonymized" / f"{key}.png")
        second = read_image(fine[key])
        pixel_changes.append(float(np.abs(first.astype(np.int16) - second.astype(np.int16)).mean()))
        transitions[(before["expression_consistent"], after["expression_consistent"])] += 1
    rng = random.Random(20261108)
    selection = {label: sorted(rng.sample(ids, min(4, len(ids))))
                 for label, ids in sorted(groups.items())}
    for label, keys in selection.items():
        edge, height = 200, 227
        sheet = Image.new("RGB", (3 * edge, height * len(keys) + 27), "#f1f3f5")
        draw = ImageDraw.Draw(sheet)
        for column, title in enumerate(("ORIGINAL ALIGNED", "ORIGINAL B1", "EXPRESSION TUNED")):
            draw.text((column * edge + 4, 6), title, fill="#202124")
        for row, key in enumerate(keys):
            tiles = (args.cache / "aligned" / f"{key}.png",
                     DELIVERY / "anonymized" / f"{key}.png", fine[key])
            captions = (f"{key}  {label}", by_method["B1"][key]["anonymized_expression"],
                        by_method["expression"][key]["anonymized_expression"])
            for column, (path, caption) in enumerate(zip(tiles, captions)):
                x, y = column * edge, 27 + row * height
                with Image.open(path) as image:
                    sheet.paste(image.convert("RGB").resize((edge, edge), Image.Resampling.LANCZOS), (x, y))
                draw.text((x + 4, y + edge + 4), caption, fill="#202124")
        sheet.save(args.evaluation / f"review_{label}.png")
    summary = {
        "matched_pairs": len(paired),
        "review_ids": selection,
        "median_pixel_change": float(np.median(pixel_changes)),
        "gained_agreement": transitions["0", "1"],
        "lost_agreement": transitions["1", "0"],
    }
    (args.evaluation / "visual_review.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
