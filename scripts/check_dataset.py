"""
Check the jacket dataset for mistakes that silently ruin training or testing:
wrong class names, broken label lines and missing splits.

Labels can be boxes or polygons. Images without a label file count as photos
without jackets.

Usage:  python scripts/check_dataset.py [--data data/green_jacket_dataset/data.yaml]
Exit code 0 = OK, 1 = problems found.
"""

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "green_jacket_dataset" / "data.yaml"
CLASSES = ["green_jacket"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def read_labels(path, num_classes=1):
    """
    Read one YOLO .txt label file. Returns (boxes, problems), with boxes as
    (x1, y1, x2, y2) from 0 to 1. A polygon becomes the box around it.
    """
    boxes, problems = [], []
    if not path.exists():
        return boxes, problems
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        where = f"{path.name}:{n}"
        try:
            cls, values = int(parts[0]), [float(v) for v in parts[1:]]
        except ValueError:
            problems.append(f"{where} non-numeric value")
            continue
        if not 0 <= cls < num_classes:
            problems.append(f"{where} class id {cls} doesn't exist (dataset has {num_classes} class(es))")
        elif not all(0.0 <= v <= 1.0 for v in values):
            problems.append(f"{where} coordinates not between 0 and 1")
        elif len(values) == 4:
            x, y, w, h = values
            if w > 0 and h > 0:
                boxes.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
            else:
                problems.append(f"{where} box has no size")
        elif len(values) >= 6 and len(values) % 2 == 0:
            xs, ys = values[::2], values[1::2]
            boxes.append((min(xs), min(ys), max(xs), max(ys)))
        else:
            problems.append(f"{where} has {len(values)} coordinates, which is neither a box nor a polygon")
    return boxes, problems


def split_images(data_path, data, split):
    """Images of one split, or None if its folder doesn't exist."""
    entry = data.get(split)
    if not entry:
        return None
    # Roboflow writes paths like '../train/images' that are really next to data.yaml
    for folder in (data_path.parent / entry, data_path.parent / str(entry).replace("../", "", 1)):
        if folder.exists():
            return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    return None


def label_for(image):
    """YOLO convention: .../images/foo.jpg -> .../labels/foo.txt"""
    parts = list(image.parts)
    if "images" not in parts:
        return image.with_suffix(".txt")
    parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
    return Path(*parts).with_suffix(".txt")


def check(data_path):
    data = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    names = data.get("names", [])
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    problems = []
    if names != CLASSES:
        problems.append(f"classes are {names}, expected {CLASSES}")

    print(f"{'split':<6} {'images':>7} {'with jackets':>13} {'without':>8} {'jackets':>8}")
    for split in SPLITS:
        images = split_images(data_path, data, split)
        if not images:
            problems.append(f"[{split}] no images found")
            continue
        with_jackets = jackets = 0
        for image in images:
            boxes, bad = read_labels(label_for(image), len(names))
            problems += [f"[{split}] {p}" for p in bad]
            with_jackets += bool(boxes)
            jackets += len(boxes)
        print(f"{split:<6} {len(images):>7} {with_jackets:>13} {len(images) - with_jackets:>8} {jackets:>8}")

    if problems:
        print(f"\n{len(problems)} problem(s) found. First 10:")
        for p in problems[:10]:
            print("  " + p)
    else:
        print("\nOK, no problems found")
    return not problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=DEFAULT_DATA, type=Path, help="The dataset's data.yaml")
    args = parser.parse_args()
    if not args.data.exists():
        sys.exit(f"{args.data} not found. See Dataset in README.md.")
    sys.exit(0 if check(args.data) else 1)


if __name__ == "__main__":
    main()
