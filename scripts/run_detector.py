"""
KOE green jacket detector: live webcam or video check.

Two YOLO26m models run on every frame:
  * person model (COCO-pretrained) finds and tracks every person
  * jacket model (models/koe_jacket_best.pt) finds green jackets
A person counts as wearing a jacket when a jacket box lies inside their box.
Green boxes mark the jackets and are always shown. Red boxes mark people
without a jacket and can be switched on and off.

Usage:  python scripts/run_detector.py [--config configs/detector.yaml] [--source 0|video.mp4]
Keys:   n = no-jacket boxes on/off, q = quit
"""

import argparse
import time
from pathlib import Path

import cv2
import torch
import yaml
from ultralytics import YOLO

from compliance import DecisionSmoother, count_people, match_jackets, merge_jackets

ROOT = Path(__file__).resolve().parent.parent
GREEN = (94, 197, 34)   # BGR
RED = (38, 38, 220)
WHITE = (255, 255, 255)
BAR_COLOR = (42, 23, 15)
HEADER_HEIGHT = 44
FONT = cv2.FONT_HERSHEY_SIMPLEX


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=ROOT / "configs" / "detector.yaml")
    parser.add_argument("--source", help="Webcam index or video file (overrides config)")
    return parser.parse_args()


def load_config(args):
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.source is not None:
        cfg["source"] = args.source
    if isinstance(cfg["source"], str) and cfg["source"].isdigit():
        cfg["source"] = int(cfg["source"])
    if not torch.cuda.is_available():
        print("WARNING: CUDA not available, running on CPU (slow). See Setup in README.md.")
        cfg["device"] = "cpu"
    return cfg


class JacketDetector:
    """Runs both models on a frame and decides who is wearing a jacket."""

    def __init__(self, cfg):
        jacket_path = ROOT / cfg["jacket_model"]
        if not jacket_path.exists():
            raise SystemExit(f"Jacket model not found: {jacket_path}")
        self.cfg = cfg
        self.jacket_model = YOLO(str(jacket_path))
        self.person_model = YOLO(str(ROOT / cfg["person_model"]))
        self.smoother = DecisionSmoother(window=cfg["smoothing_frames"])
        self.common = dict(device=cfg["device"], verbose=False)

    def process(self, frame, show_no_jacket=False):
        """Draw the boxes on the frame and return its counts."""
        cfg = self.cfg
        people = self.person_model.track(
            frame, persist=True, classes=[0], conf=cfg["person_conf"], imgsz=cfg["person_imgsz"],
            tracker=cfg["person_tracker"], **self.common
        )[0].boxes
        person_boxes = people.xyxy.tolist()
        track_ids = people.id.int().tolist() if people.id is not None else [None] * len(person_boxes)
        jackets = self.jacket_model.predict(
            frame, conf=cfg["jacket_conf"], imgsz=cfg["imgsz"], **self.common
        )[0].boxes
        jacket_boxes = jackets.xyxy.tolist()

        owners = match_jackets(person_boxes, jacket_boxes, cfg["min_jacket_overlap"])
        wearing = [i in owners for i in range(len(person_boxes))]
        decisions = [self.smoother.update(tid, w) for tid, w in zip(track_ids, wearing)]
        self.smoother.prune({tid for tid in track_ids if tid is not None})

        if show_no_jacket:
            for box, now, smoothed in zip(person_boxes, wearing, decisions):
                if not (now or smoothed):  # never put a red box on someone whose jacket is boxed
                    draw_box(frame, box, RED, "No jacket")
        for box, score in merge_jackets(jacket_boxes, jackets.conf.tolist(), owners):
            draw_box(frame, box, GREEN, f"Green jacket {score:.2f}")
        return count_people(decisions, owners)


def draw_box(frame, box, color, label):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.6, 2)
    y = max(y1, HEADER_HEIGHT + th + 10)  # keep the label below the header bar
    x = max(0, min(x1, frame.shape[1] - tw - 8))
    cv2.rectangle(frame, (x, y - th - 10), (x + tw + 8, y), color, -1)
    cv2.putText(frame, label, (x + 4, y - 6), FONT, 0.6, WHITE, 2)


def draw_header(frame, counts, fps, show_no_jacket):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], HEADER_HEIGHT), BAR_COLOR, -1)
    x = 14
    for text, color in (
        (f"People {counts['people']}", WHITE),
        (f"Jacket {counts['with_jacket']}", GREEN),
        (f"No jacket {counts['without_jacket']}", RED),
        (f"{fps:.1f} FPS", WHITE),
        (f"[n] no-jacket boxes {'on' if show_no_jacket else 'off'}", WHITE),
    ):
        cv2.putText(frame, text, (x, 29), FONT, 0.7, color, 2)
        x += cv2.getTextSize(text, FONT, 0.7, 2)[0][0] + 28


def main():
    cfg = load_config(parse_args())
    detector = JacketDetector(cfg)

    cap = cv2.VideoCapture(cfg["source"])
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source {cfg['source']!r}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["height"])

    show_no_jacket = cfg["show_no_jacket"]
    fps, last = 0.0, time.perf_counter()
    while True:
        grabbed, frame = cap.read()
        if not grabbed:
            break
        counts = detector.process(frame, show_no_jacket)

        now = time.perf_counter()
        current = 1 / max(now - last, 1e-6)
        fps = 0.9 * fps + 0.1 * current if fps else current
        last = now
        draw_header(frame, counts, fps, show_no_jacket)

        cv2.imshow("KOE Green Jacket Detector", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("n"):
            show_no_jacket = not show_no_jacket

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
