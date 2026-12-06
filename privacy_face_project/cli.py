from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from privacy_face.core import analyze_image_pair, save_image
from privacy_face.config import path as configured_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Anonymize a face and compare identity/emotion outputs."
    )
    parser.add_argument("--input", required=True, help="Input image path.")
    parser.add_argument(
        "--output",
        default="",
        help="Output image path. Defaults to the outputs directory in config.json.",
    )
    parser.add_argument(
        "--method",
        choices=["mosaic", "blur", "solid", "bilateral"],
        default="mosaic",
    )
    parser.add_argument("--strength", type=int, default=18)
    parser.add_argument(
        "--no-models",
        action="store_true",
        help="Only anonymize; skip identity and emotion inference.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_path = (
            configured_path("outputs", "outputs")
            / f"{input_path.stem}_{args.method}_{stamp}.jpg"
        )

    result = analyze_image_pair(
        image=input_path,
        method=args.method,
        strength=args.strength,
        include_models=not args.no_models,
    )
    anonymized = result.pop("anonymized_image")
    output_path = save_image(anonymized, output_path)

    result["input_path"] = str(input_path)
    result["output_path"] = str(output_path)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
