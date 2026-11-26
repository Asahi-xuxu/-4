"""Recreate the published B1 condition and cache it for expression fine-tuning."""

import argparse
import csv
import os
from pathlib import Path
import random
import sys

import cv2
import numpy as np

from geometry import DATA, ROOT, read_image, write_image

BASELINE = ROOT.parent / "GANonymization"
DELIVERY = BASELINE / "delivery"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def select(output, train_count):
    delivered = {row["pair_id"] for row in read_csv(DELIVERY / "pairs.csv")}
    prepared = read_csv(ROOT / "runs/geometry/samples.csv")
    training = [row["pair_id"] for row in prepared
                if row["split"] == "train" and row["status"] == "ok" and row["pair_id"] in delivered]
    val = [row for row in read_csv(ROOT / "runs/M1-mask-ab/pair_results.csv")
           if row["method"] == "crop" and row["pair_id"] in delivered]
    rng = random.Random(20261108)
    train = [(key, "train", "") for key in sorted(rng.sample(training, train_count))]
    non_happy = [row for row in val if row["original_expression"] != "happiness"]
    happy = [row for row in val if row["original_expression"] == "happiness"]
    validation = [(row["pair_id"], "val", row["original_expression"])
                  for row in non_happy + rng.sample(happy, 45)]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "samples.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("pair_id", "split", "reference_prediction"))
        writer.writerows(train + sorted(validation))
    print(f"Selected {len(train)} train and {len(validation)} validation images.")


def prepare(output, shard, shards, limit):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("DEEPFACE_HOME", str(BASELINE / "checkpoints"))
    import mediapipe as mp
    from retinaface import RetinaFace

    sys.path.insert(0, str(BASELINE / "src"))
    from pipeline import mediapipe_resources, resize_pad

    cv2.setNumThreads(1)
    mediapipe_resources(mp)
    RetinaFace.build_model()
    crops = output / "aligned"
    conditions = output / "conditions"
    crops.mkdir(parents=True, exist_ok=True)
    conditions.mkdir(parents=True, exist_ok=True)
    rows = read_csv(output / "samples.csv")[shard::shards]
    if limit:
        rows = rows[:limit]
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as mesh:
        for index, row in enumerate(rows, 1):
            key = row["pair_id"]
            target = crops / f"{key}.png"
            condition = conditions / f"{key}.png"
            if not (target.is_file() and condition.is_file()):
                source = read_image(DATA / "images" / f"{key}.jpg")
                faces = RetinaFace.extract_faces(source, align=True)
                if len(faces) != 1:
                    raise ValueError(f"{key}: expected one face, got {len(faces)}")
                aligned = resize_pad(faces[0][:, :, ::-1])
                result = mesh.process(cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB))
                if not result.multi_face_landmarks:
                    raise ValueError(f"{key}: FaceMesh returned no face")
                landmarks = result.multi_face_landmarks[0]
                points = np.zeros_like(aligned)
                mp.solutions.drawing_utils.draw_landmarks(
                    points, landmarks, landmark_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                        color=(255, 255, 255), thickness=1, circle_radius=0,
                    ),
                )
                for path, image in ((target, aligned), (condition, points[:, :, 0])):
                    temporary = path.with_suffix(".tmp.png")
                    write_image(temporary, image)
                    temporary.replace(path)
            if index % 25 == 0 or index == len(rows):
                print(f"Shard {shard}: {index}/{len(rows)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--train", type=int, default=320)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.select:
        select(args.out, args.train)
    else:
        prepare(args.out, args.shard, args.shards, args.limit)


if __name__ == "__main__":
    main()
