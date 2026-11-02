"""
Check the downloaded Roboflow dataset before training.

Catches the mistakes that silently ruin a training run:
  * wrong class name or extra classes (must be exactly what configs/dataset.yaml says)
  * broken label lines (polygons instead of boxes, coordinates outside 0-1)
  * images with no label file at all
  * too few jacket images / negative images compared with the targets in configs/dataset.yaml

Usage:  python scripts/check_dataset.py [--data data/koe-green-jacket-v1/data.yaml]
Exit code 0 = OK to train, 1 = fix the problems first.
"""

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def parse_label_file(path, num_classes):
    """Return (number of boxes, list of problems) for one YOLO .txt label file."""
    boxes, problems = 0, []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        where = f"{path.name}:{n}"
        if len(parts) != 5:
            hint = " (polygon? export as YOLOv8 *object detection*)" if len(parts) > 5 else ""
            problems.append(f"{where} expected 5 values, got {len(parts)}{hint}")
            continue
        try:
            cls = int(float(parts[0]))
            coords = [float(v) for v in parts[1:]]
        except ValueError:
            problems.append(f"{where} non-numeric value")
            continue
        if not 0 <= cls < num_classes:
            problems.append(f"{where} class id {cls} doesn't exist (dataset has {num_classes} class(es))")
            continue
        if not all(0.0 <= v <= 1.0 for v in coords) or coords[2] <= 0 or coords[3] <= 0:
            problems.append(f"{where} coordinates not between 0 and 1")
            continue
        boxes += 1
    return boxes, problems


def resolve_split(data_yaml, entry):
    """Roboflow writes paths like '../train/images'; try them relative to data.yaml and its folder."""
    if not entry:
        return None
    base = data_yaml.parent
    candidates = [base / entry, base / str(entry).replace("../", "", 1)]
    for c in candidates:
        if c.exists():
            return c.resolve()
    return candidates[0]


def label_for(image):
    """YOLO convention: .../images/foo.jpg -> .../labels/foo.txt"""
    parts = list(image.parts)
    idx = len(parts) - 1 - parts[::-1].index("images") if "images" in parts else None
    if idx is None:
        return image.with_suffix(".txt")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def scan(img_dir, num_classes):
    stats = {"images": 0, "with_jacket": 0, "no_boxes": 0, "missing_label": 0, "boxes": 0, "problems": []}
    for image in sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS):
        stats["images"] += 1
        label = label_for(image)
        if not label.exists():
            stats["missing_label"] += 1
            continue
        boxes, problems = parse_label_file(label, num_classes)
        stats["problems"] += problems
        stats["boxes"] += boxes
        if boxes:
            stats["with_jacket"] += 1
        elif not problems:
            stats["no_boxes"] += 1
    return stats


def check(data_path, dataset_cfg):
    ok = True
    data = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    names = data.get("names", [])
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    expected = [c["name"] for c in dataset_cfg.get("classes", [])]

    print(f"Dataset: {data_path}")
    print(f"Classes: {names}")
    if expected and names != expected:
        ok = False
        print(f"!! ERROR: classes should be exactly {expected} (configs/dataset.yaml).")
        print("   Fix the class name in Roboflow and export a new version - a typo here breaks training.")

    print(f"\n{'split':<6} {'images':>7} {'with jacket':>12} {'no boxes':>9} {'NO LABEL FILE':>14} {'jacket boxes':>13}")
    totals = {"with_jacket": 0, "no_boxes": 0}
    problems = []
    for split in SPLITS:
        img_dir = resolve_split(data_path, data.get(split))
        if img_dir is None or not img_dir.exists():
            print(f"{split:<6} {'(missing)':>7}")
            if split != "test":
                ok = False
            continue
        s = scan(img_dir, len(names))
        print(f"{split:<6} {s['images']:>7} {s['with_jacket']:>12} {s['no_boxes']:>9} {s['missing_label']:>14} {s['boxes']:>13}")
        totals["with_jacket"] += s["with_jacket"]
        totals["no_boxes"] += s["no_boxes"]
        problems += [f"[{split}] {p}" for p in s["problems"]]
        if s["images"] == 0:
            ok = False
            print(f"   !! ERROR: no images in {img_dir}")
        if s["missing_label"]:
            print(f"   !  {s['missing_label']} image(s) have no label file - Ultralytics treats them as 'no jacket'.")

    if problems:
        ok = False
        print(f"\n!! ERROR: {len(problems)} broken label line(s). First 10:")
        for p in problems[:10]:
            print("   " + p)

    targets = dataset_cfg.get("targets", {})
    want_pos = targets.get("positive_images", 0)
    want_neg = targets.get("hard_negative_images", 0) + targets.get("other_negative_images", 0)
    print("\nAgainst the Dataset V1 targets (configs/dataset.yaml) - counts include Roboflow copies, if any:")
    print(f"   images with a jacket: {totals['with_jacket']:>5} / {want_pos} target")
    print(f"   negative images:      {totals['no_boxes']:>5} / {want_neg} target (hard + other negatives)")
    if totals["with_jacket"] < want_pos or totals["no_boxes"] < want_neg:
        print("   !  Below target - training will run, but expect weaker results (README fallback rule: >= 250 images).")
    if data.get("test") is None:
        print("   !  No test split - the README's accuracy targets are measured on the test split.")

    print("\nRESULT: " + ("OK - ready to train" if ok else "PROBLEMS FOUND - fix the errors above"))
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    train_cfg = yaml.safe_load((ROOT / "configs" / "train.yaml").read_text(encoding="utf-8"))
    parser.add_argument("--data", default=ROOT / train_cfg["data"], type=Path,
                        help="data.yaml of the dataset (default: 'data' in configs/train.yaml)")
    parser.add_argument("--dataset-config", default=ROOT / "configs" / "dataset.yaml", type=Path)
    args = parser.parse_args()

    if not args.data.exists():
        sys.exit(f"{args.data} not found. Download the dataset first: python scripts/download_dataset.py")
    dataset_cfg = yaml.safe_load(args.dataset_config.read_text(encoding="utf-8"))
    sys.exit(0 if check(args.data, dataset_cfg) else 1)


if __name__ == "__main__":
    main()
