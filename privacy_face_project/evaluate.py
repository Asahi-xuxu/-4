from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from privacy_face.core import (
    evaluate_emotion_directory,
    evaluate_identity_directory,
)
from privacy_face.config import path as configured_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch privacy/utility evaluation for the course project."
    )
    subparsers = parser.add_subparsers(dest="task", required=True)

    identity = subparsers.add_parser("identity")
    identity.add_argument("--reference-root", required=True)
    identity.add_argument("--original-test-root", required=True)
    identity.add_argument("--anonymized-test-root", default="")
    identity.add_argument(
        "--method",
        choices=["mosaic", "blur", "solid", "bilateral"],
        default="mosaic",
    )
    identity.add_argument("--strength", type=int, default=18)
    identity.add_argument(
        "--identity-model",
        choices=["ArcFace", "Facenet512", "SFace", "GhostFaceNet"],
        default="ArcFace",
    )
    identity.add_argument("--limit", type=int, default=0)
    identity.add_argument("--output", default="")

    emotion = subparsers.add_parser("emotion")
    emotion.add_argument("--original-root", required=True)
    emotion.add_argument("--anonymized-root", default="")
    emotion.add_argument(
        "--method",
        choices=["mosaic", "blur", "solid", "bilateral"],
        default="mosaic",
    )
    emotion.add_argument("--strength", type=int, default=18)
    emotion.add_argument("--limit", type=int, default=0)
    emotion.add_argument("--output", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.task == "identity":
        result = evaluate_identity_directory(
            reference_root=args.reference_root,
            original_test_root=args.original_test_root,
            anonymized_test_root=(
                args.anonymized_test_root or args.original_test_root
            ),
            method=args.method,
            strength=args.strength,
            identity_model=args.identity_model,
            limit=args.limit,
        )
    else:
        result = evaluate_emotion_directory(
            original_root=args.original_root,
            anonymized_root=(
                args.anonymized_root or args.original_root
            ),
            method=args.method,
            strength=args.strength,
            limit=args.limit,
        )

    report_path = Path(args.output).expanduser() if args.output else (
        configured_path("outputs", "outputs")
        / f"{args.task}_{datetime.now():%Y%m%d_%H%M%S}.json"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    result["report_path"] = str(report_path.resolve())
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
