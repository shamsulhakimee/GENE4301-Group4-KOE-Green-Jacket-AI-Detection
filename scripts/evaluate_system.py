"""
Measure how often the app is right about each person, on the labelled images.

`yolo detect val` scores the jacket boxes. This scores the app's decision,
jacket or no jacket, for every person the person model finds:
  * truth      the labelled jackets, matched to people with the app's own rule
  * app        the detected jackets, matched the same way
It uses still images, so there is no smoothing over frames. People the person
model misses are not counted.

Usage:  python scripts/evaluate_system.py [--split test] [--save-errors errors]
"""

import argparse
import sys
from pathlib import Path

import cv2
import torch
import yaml
from ultralytics import YOLO

from check_dataset import DEFAULT_DATA, label_for, read_labels, split_images
from compliance import match_jackets

ROOT = Path(__file__).resolve().parent.parent
GREEN, RED, YELLOW = (94, 197, 34), (38, 38, 220), (0, 220, 255)  # BGR


def save_error(frame, people, truth, shown, labels, path):
    """Yellow = labelled jackets. Only the people the app got wrong are boxed."""
    for box in labels:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), YELLOW, 1)
    for box, t, s in zip(people, truth, shown):
        if t == s:
            continue
        x1, y1, x2, y2 = map(int, box)
        color = GREEN if s else RED
        text = "app: jacket, truth: none" if s else "app: none, truth: jacket"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, text, (x1 + 3, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.imwrite(str(path), frame)


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.1f}%)" if b else "n/a"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=DEFAULT_DATA, type=Path, help="The dataset's data.yaml")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--save-errors", type=Path, help="Folder for images of the mistakes (these show students)")
    args = parser.parse_args()

    if not args.data.exists():
        sys.exit(f"{args.data} not found. See Dataset in README.md.")
    images = split_images(args.data, yaml.safe_load(args.data.read_text(encoding="utf-8")), args.split)
    if not images:
        sys.exit(f"No images for split '{args.split}' in {args.data}")
    if args.save_errors:
        args.save_errors.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load((ROOT / "configs" / "detector.yaml").read_text(encoding="utf-8"))
    common = dict(device=cfg["device"] if torch.cuda.is_available() else "cpu", verbose=False)
    person_model = YOLO(str(ROOT / cfg["person_model"]))
    jacket_model = YOLO(str(ROOT / cfg["jacket_model"]))

    tally = {(t, s): 0 for t in (True, False) for s in (True, False)}  # (truth, shown by app)
    for image in images:
        frame = cv2.imread(str(image))
        height, width = frame.shape[:2]
        people = person_model.predict(
            frame, classes=[0], conf=cfg["person_conf"], imgsz=cfg["person_imgsz"], **common
        )[0].boxes.xyxy.tolist()
        detected = jacket_model.predict(
            frame, conf=cfg["jacket_conf"], imgsz=cfg["imgsz"], **common
        )[0].boxes.xyxy.tolist()
        labels = [(x1 * width, y1 * height, x2 * width, y2 * height)
                  for x1, y1, x2, y2 in read_labels(label_for(image))[0]]

        def wearing(jackets):
            owners = match_jackets(people, jackets, cfg["min_jacket_overlap"])
            return [i in owners for i in range(len(people))]

        truth, shown = wearing(labels), wearing(detected)
        for pair in zip(truth, shown):
            tally[pair] += 1
        if args.save_errors and truth != shown:
            save_error(frame, people, truth, shown, labels, args.save_errors / image.name)

    with_jacket = tally[True, True] + tally[True, False]
    without = tally[False, True] + tally[False, False]
    print(f"{args.split}: {len(images)} images, {with_jacket + without} people found")
    print(f"  Correct decision             {pct(tally[True, True] + tally[False, False], with_jacket + without)}")
    print(f"  Wearing, shown as jacket     {pct(tally[True, True], with_jacket)}")
    print(f"  Not wearing, shown as none   {pct(tally[False, False], without)}")
    if args.save_errors:
        print(f"Mistakes saved to {args.save_errors.resolve()}. Don't share them, they show students.")


if __name__ == "__main__":
    main()
