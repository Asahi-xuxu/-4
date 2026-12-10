"""Predict one already-cropped face without identity/GAN model inference."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from privacy_face import analyze_emotion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Cropped RGB/gray face")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze_emotion(args.input)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
