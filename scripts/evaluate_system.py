"""
Estimate the system's PASS/FAIL accuracy per student on the labelled test images.

`yolo detect val` scores the jacket boxes; this scores the actual decision the app makes.
For every test image:
  * the person model finds people (same settings as configs/detector.yaml),
  * TRUE status   = match_jackets(people, hand-drawn jacket labels),
  * PREDICTED     = match_jackets(people, jacket model detections),
using the same rule as run_detector.py.

Reports the README targets:
  * Correct PASS/FAIL status per student  (target >= 90%, minimum 85%)
  * False PASS rate = students without the jacket shown PASS  (target <= 5%, minimum 10%)
This is an offline estimate from still images (no smoothing over frames); the README's
official numbers still come from workshop trial sessions. Students the person model
misses entirely are not counted.

Usage:  python scripts/evaluate_system.py [--model models/koe_jacket_best.pt] [--split test] [--save-errors errors/]
"""

import argparse
import sys
from pathlib import Path

import cv2
import torch
import yaml
from ultralytics import YOLO

from check_dataset import IMAGE_EXTS, label_for, resolve_split
from compliance import match_jackets

ROOT = Path(__file__).resolve().parent.parent
PASS_COLOR, FAIL_COLOR, TRUTH_COLOR = (94, 197, 34), (38, 38, 220), (230, 200, 40)


def truth_jackets(image_path, width, height):
    """Hand-drawn jacket boxes for one image, converted to pixel (x1, y1, x2, y2)."""
    label = label_for(image_path)
    if not label.exists():
        return []
    boxes = []
    for line in label.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        xc, yc, w, h = (float(v) for v in parts[1:])
        boxes.append(((xc - w / 2) * width, (yc - h / 2) * height, (xc + w / 2) * width, (yc + h / 2) * height))
    return boxes


def save_error(frame, people, truth, predicted, jackets, out_path):
    for box in jackets:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), TRUTH_COLOR, 1)
    for box, t, p in zip(people, truth, predicted):
        x1, y1, x2, y2 = map(int, box)
        color = PASS_COLOR if p else FAIL_COLOR
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"shown {'PASS' if p else 'FAIL'}" + ("" if t == p else f" (truth {'PASS' if t else 'FAIL'})")
        cv2.putText(frame, text, (x1 + 3, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.imwrite(str(out_path), frame)


def pct(a, b):
    return f"{100 * a / b:5.1f}%" if b else "  n/a"


def main():
    det = yaml.safe_load((ROOT / "configs" / "detector.yaml").read_text(encoding="utf-8"))
    train_cfg = yaml.safe_load((ROOT / "configs" / "train.yaml").read_text(encoding="utf-8"))

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=ROOT / det["jacket_model"], type=Path, help="Trained jacket model")
    parser.add_argument("--data", default=ROOT / train_cfg["data"], type=Path, help="Dataset data.yaml")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--save-errors", type=Path, help="Folder for annotated images of the mistakes")
    args = parser.parse_args()

    if not args.model.exists():
        sys.exit(f"No jacket model at {args.model}. Train one first (README: Training).")
    data = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    img_dir = resolve_split(args.data, data.get(args.split))
    if img_dir is None or not img_dir.exists():
        sys.exit(f"Split '{args.split}' not found in {args.data}")
    images = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)

    device = det["device"] if torch.cuda.is_available() else "cpu"
    common = dict(device=device, imgsz=det["imgsz"], iou=det["iou"], verbose=False)
    person_model, jacket_model = YOLO(det["person_model"]), YOLO(str(args.model))
    if args.save_errors:
        args.save_errors.mkdir(parents=True, exist_ok=True)

    correct_pass = correct_fail = false_pass = false_fail = 0
    for i, image_path in enumerate(images, 1):
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        people = person_model.predict(frame, classes=[0], conf=det["person_conf"], **common)[0].boxes.xyxy.tolist()
        if not people:
            continue
        jackets = jacket_model.predict(frame, conf=det["jacket_conf"], **common)[0].boxes.xyxy.tolist()
        truth = match_jackets(people, truth_jackets(image_path, w, h), det["min_jacket_overlap"])
        predicted = match_jackets(people, jackets, det["min_jacket_overlap"])

        for t, p in zip(truth, predicted):
            if t and p:
                correct_pass += 1
            elif not t and not p:
                correct_fail += 1
            elif p:
                false_pass += 1
            else:
                false_fail += 1
        if args.save_errors and truth != predicted:
            save_error(frame, people, truth, predicted, jackets, args.save_errors / image_path.name)
        if i % 50 == 0:
            print(f"  {i}/{len(images)} images...")

    total = correct_pass + correct_fail + false_pass + false_fail
    no_jacket = correct_fail + false_pass
    print(f"\nPASS/FAIL check on the '{args.split}' split: {len(images)} images, {total} detected students")
    print("                          shown PASS   shown FAIL")
    print(f"  wearing the jacket      {correct_pass:>10}   {false_fail:>10}")
    print(f"  not wearing it          {false_pass:>10}   {correct_fail:>10}")
    print(f"\n  Correct status per student  {pct(correct_pass + correct_fail, total)}   (README target >= 90%, minimum 85%)")
    print(f"  False PASS rate             {pct(false_pass, no_jacket)}   (README target <= 5%, minimum 10%)")
    print(f"  Wrongly flagged (FAIL)      {pct(false_fail, correct_pass + false_fail)}   (students in the jacket shown FAIL)")
    if no_jacket == 0:
        print("\n!  No students without the jacket in this split, so the false PASS rate can't be measured.")
    if args.save_errors:
        print(f"\nMistakes saved to {args.save_errors} (yellow = hand-drawn jacket boxes)")


if __name__ == "__main__":
    main()
