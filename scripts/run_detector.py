"""
KOE green jacket detector: live webcam or video check.

Two YOLO26m models run on every frame:
  * person model (COCO-pretrained) finds and tracks every person
  * jacket model (models/koe_jacket_best.pt) finds green jackets
A person counts as wearing a jacket when a jacket box lies inside their box.
Green boxes mark the jackets and are always shown. Red boxes mark people
without a jacket and can be switched on and off. Someone without a jacket for
alert_after_seconds raises an alert, which is logged to a CSV file.

Usage:  python scripts/run_detector.py [--source 0|video.mp4] [--imgsz 640]
        python scripts/run_detector.py --source video.mp4 --save runs/result.mp4 --stride 3
Keys:   n = no-jacket boxes on/off, q = quit
"""

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
import torch
import yaml
from ultralytics import YOLO

from compliance import DecisionSmoother, NoJacketAlerter, count_people, match_jackets, merge_jackets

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
    parser.add_argument("--imgsz", type=int, help="Image size for both models (overrides config)")
    parser.add_argument("--save", type=Path, help="Write the result to this .mp4 (video files only)")
    parser.add_argument("--stride", type=int, default=1, help="Process every Nth frame (video files only)")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be 1 or more")
    return args


def load_config(args):
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.source is not None:
        cfg["source"] = args.source
    if args.imgsz is not None:
        cfg["imgsz"] = cfg["person_imgsz"] = args.imgsz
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
        self.alerter = NoJacketAlerter(alert_after=cfg["alert_after_seconds"])
        self.common = dict(device=cfg["device"], verbose=False)

    def process(self, frame, now, show_no_jacket=False):
        """
        Draw the boxes on the frame. `now` is the time in seconds.
        Returns (counts, new alerts as (track ID, seconds without a jacket)).
        """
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

        alerts = []
        for tid, ok in zip(track_ids, decisions):
            seconds = self.alerter.update(tid, ok, now)
            if seconds is not None:
                alerts.append((tid, seconds))
        self.alerter.prune(now)

        if show_no_jacket:
            for box, tid, raw, smoothed in zip(person_boxes, track_ids, wearing, decisions):
                if not (raw or smoothed):  # never put a red box on someone whose jacket is boxed
                    draw_box(frame, box, RED, "NO JACKET!" if self.alerter.is_alerting(tid) else "No jacket")
        for box, score in merge_jackets(jacket_boxes, jackets.conf.tolist(), owners):
            draw_box(frame, box, GREEN, f"Green jacket {score:.2f}")
        counts = count_people(decisions, owners)
        counts["alerts"] = sum(self.alerter.is_alerting(tid) for tid in track_ids)
        return counts, alerts


def log_alert(log_dir, track_id, seconds):
    """Add one alert to today's CSV. No images are stored."""
    path = ROOT / log_dir / f"alerts_{datetime.now():%Y%m%d}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["time", "track_id", "seconds_without_jacket"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"), track_id, round(seconds, 1)])
    print(f"ALERT: person {track_id} has had no jacket for {seconds:.0f} s (logged to {path})")


def open_video_writer(path, source, fps, frame):
    path = path.resolve()
    if path == Path(source).resolve():
        raise SystemExit("--save must not be the same file as --source")
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frame.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise SystemExit(f"Could not write video to {path}")
    return writer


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
        (f"Alerts {counts['alerts']}", RED if counts["alerts"] else WHITE),
        (f"{fps:.1f} FPS", WHITE),
        (f"[n] no-jacket boxes {'on' if show_no_jacket else 'off'}", WHITE),
    ):
        cv2.putText(frame, text, (x, 29), FONT, 0.7, color, 2)
        x += cv2.getTextSize(text, FONT, 0.7, 2)[0][0] + 28


def main():
    args = parse_args()
    cfg = load_config(args)
    is_file = not isinstance(cfg["source"], int)
    if not is_file and (args.save or args.stride > 1):
        raise SystemExit("--save and --stride only work with a video file (--source video.mp4)")
    detector = JacketDetector(cfg)

    cap = cv2.VideoCapture(cfg["source"])
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source {cfg['source']!r}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["height"])

    show_no_jacket = cfg["show_no_jacket"]
    video_fps = (cap.get(cv2.CAP_PROP_FPS) or 30.0) if is_file else None
    video_writer, frame_index = None, -1
    fps, last = 0.0, time.perf_counter()
    try:
        while True:
            grabbed, frame = cap.read()
            if not grabbed:
                break
            frame_index += 1
            if frame_index % args.stride:
                continue

            # Alerts on a video file follow the video's own time, not the processing speed
            now = frame_index / video_fps if is_file else time.monotonic()
            counts, alerts = detector.process(frame, now, show_no_jacket)
            for track_id, seconds in alerts:
                log_alert(cfg["log_dir"], track_id, seconds)

            tick = time.perf_counter()
            current = 1 / max(tick - last, 1e-6)
            fps = 0.9 * fps + 0.1 * current if fps else current
            last = tick
            draw_header(frame, counts, fps, show_no_jacket)

            if args.save:
                if video_writer is None:
                    video_writer = open_video_writer(args.save, cfg["source"], video_fps / args.stride, frame)
                video_writer.write(frame)

            cv2.imshow("KOE Green Jacket Detector", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("n"):
                show_no_jacket = not show_no_jacket
    finally:
        cap.release()
        if video_writer is not None:
            video_writer.release()
            print(f"Saved {args.save.resolve()}")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
