"""
KOE green jacket detector: live webcam or video check.

Two YOLO26m models run on every frame:
  * person model (COCO-pretrained) finds and tracks every person
  * jacket model (models/koe_jacket_best.pt) finds green jackets
A person is marked JACKET when a jacket box lies inside their box, otherwise
NO JACKET.

Usage:  python scripts/run_detector.py [--config configs/detector.yaml] [--source 0|video.mp4]
Press q to quit.
"""

import argparse
import time
from pathlib import Path

import cv2
import torch
import yaml
from ultralytics import YOLO

from compliance import DecisionSmoother, count_people, match_jackets

ROOT = Path(__file__).resolve().parent.parent
GREEN = (94, 197, 34)   # BGR
RED = (38, 38, 220)
CYAN = (230, 200, 40)
WHITE = (255, 255, 255)
BAR_COLOR = (42, 23, 15)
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
        self.common = dict(device=cfg["device"], imgsz=cfg["imgsz"], verbose=False)

    def process(self, frame):
        """Draw the decisions on the frame and return its counts."""
        cfg = self.cfg
        people = self.person_model.track(
            frame, persist=True, classes=[0], conf=cfg["person_conf"], **self.common
        )[0].boxes
        person_boxes = people.xyxy.tolist()
        track_ids = people.id.int().tolist() if people.id is not None else [None] * len(person_boxes)
        jacket_boxes = self.jacket_model.predict(
            frame, conf=cfg["jacket_conf"], **self.common
        )[0].boxes.xyxy.tolist()

        wearing, unmatched = match_jackets(person_boxes, jacket_boxes, cfg["min_jacket_overlap"])
        decisions = [self.smoother.update(tid, w) for tid, w in zip(track_ids, wearing)]
        self.smoother.prune({tid for tid in track_ids if tid is not None})

        for j, box in enumerate(jacket_boxes):
            if j in unmatched:
                draw_box(frame, box, GREEN, "JACKET")
            else:
                draw_box(frame, box, CYAN, thickness=1)
        for box, tid, ok in zip(person_boxes, track_ids, decisions):
            tag = f"ID {tid} " if tid is not None else ""
            draw_box(frame, box, GREEN if ok else RED, f"{tag}{'JACKET' if ok else 'NO JACKET'}")
        return count_people(decisions, unmatched)


def draw_box(frame, box, color, label=None, thickness=2):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    if label:
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.6, 2)
        y = max(y1, th + 10)  # keep the label on screen when the box touches the top
        cv2.rectangle(frame, (x1, y - th - 10), (x1 + tw + 8, y), color, -1)
        cv2.putText(frame, label, (x1 + 4, y - 6), FONT, 0.6, WHITE, 2)


def draw_header(frame, counts, fps):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 44), BAR_COLOR, -1)
    x = 14
    for text, color in (
        (f"People {counts['people']}", WHITE),
        (f"Jacket {counts['with_jacket']}", GREEN),
        (f"No jacket {counts['without_jacket']}", RED),
        (f"{fps:.1f} FPS", WHITE),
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

    fps, last = 0.0, time.perf_counter()
    while True:
        grabbed, frame = cap.read()
        if not grabbed:
            break
        counts = detector.process(frame)

        now = time.perf_counter()
        current = 1 / max(now - last, 1e-6)
        fps = 0.9 * fps + 0.1 * current if fps else current
        last = now
        draw_header(frame, counts, fps)

        cv2.imshow("KOE Green Jacket Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
