"""Build three-column contact sheets of pilot expression disagreements."""

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.pairs.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    pairs = {(row["method"], row["pair_id"]): row for row in rows}
    ids = sorted({row["pair_id"] for row in rows if row["poster"] == "0"})
    args.output.mkdir(parents=True, exist_ok=True)
    edge, gap, row_height = 176, 12, 215
    for start in range(0, len(ids), 6):
        group = ids[start:start + 6]
        canvas = Image.new("RGB", (edge * 3 + gap * 4, row_height * len(group) + 38), "#f1f3f5")
        draw = ImageDraw.Draw(canvas)
        for column, header in enumerate(("ORIGINAL", "B0 / HEAD SEGMENTATION", "B1 / DIRECT")):
            draw.text((gap + column * (edge + gap), 12), header, fill="#202124")
        for index, key in enumerate(group):
            b0, b1 = [pairs[(name, key)] for name in ("B0", "B1")]
            items = [(b0["original_path"], b0["original_expression"]),
                     (b0["anonymized_path"], b0["anonymized_expression"]),
                     (b1["anonymized_path"], b1["anonymized_expression"])]
            for column, (path, expression) in enumerate(items):
                x, y = gap + column * (edge + gap), 38 + index * row_height
                with Image.open(path) as source:
                    tile = ImageOps.pad(source.convert("RGB"), (edge, edge), color="black")
                canvas.paste(tile, (x, y))
                draw.text((x, y + edge + 7), f"{key}  {expression}", fill="#202124")
        canvas.save(args.output / f"disagreements_{start // 6 + 1:02}.png")
    print(f"{len(ids)} unique disagreements")


if __name__ == "__main__":
    main()
