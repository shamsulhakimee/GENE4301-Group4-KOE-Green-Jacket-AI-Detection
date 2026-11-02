"""
KOE Green Jacket detector — live webcam PASS/FAIL check on the laptop GPU.

Two models run on every frame:
  * person model (COCO-pretrained YOLOv8n) finds and tracks every person
  * jacket model (our trained YOLOv8n) finds KOE Green Jackets
A person is PASS when a jacket lies inside their box, otherwise FAIL.

If the jacket model file doesn't exist yet, the app still runs with person
detection only (everyone shows FAIL) so the pipeline can be built early.

Usage:  python scripts/run_detector.py [--config configs/detector.yaml] [--source 0|video.mp4]
Press q to quit.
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

from compliance import DecisionSmoother, FailAlerter, match_jackets

ROOT = Path(__file__).resolve().parent.parent
PASS_COLOR = (94, 197, 34)   # BGR green
FAIL_COLOR = (38, 38, 220)   # BGR red
JACKET_COLOR = (230, 200, 40)
BAR_COLOR = (42, 23, 15)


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
        print("WARNING: CUDA not available — running on CPU (slow). See docs/laptop_setup.md.")
        cfg["device"], cfg["half"] = "cpu", False
    return cfg


def draw_box(frame, box, color, label=None, thickness=2):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 8, y1), color, -1)
        cv2.putText(frame, label, (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def draw_header(frame, n_pass, n_fail, fps, note):
    w = frame.shape[1]
    cv2.rectangle(frame, (0, 0), (w, 44), BAR_COLOR, -1)
    cv2.putText(frame, "KOE GREEN JACKET CHECK", (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"PASS {n_pass}", (330, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.7, PASS_COLOR, 2)
    cv2.putText(frame, f"FAIL {n_fail}", (440, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.7, FAIL_COLOR, 2)
    cv2.putText(frame, f"{fps:.1f} FPS", (w - 130, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if note:
        cv2.putText(frame, note, (14, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)


def open_alert_log(log_dir):
    """Append-mode CSV of NO-JACKET alerts: time, track ID, seconds in FAIL. No images are stored."""
    path = ROOT / log_dir / f"alerts_{datetime.now():%Y%m%d}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    f = open(path, "a", newline="", encoding="utf-8")
    writer = csv.writer(f)
    if new_file:
        writer.writerow(["time", "track_id", "seconds_in_fail"])
    return f, writer, path


def main():
    args = parse_args()
    cfg = load_config(args)

    person_model = YOLO(cfg["person_model"])
    jacket_path = ROOT / cfg["jacket_model"]
    jacket_model = YOLO(str(jacket_path)) if jacket_path.exists() else None
    note = None if jacket_model else f"No jacket model at {cfg['jacket_model']} — person detection only"
    if note:
        print(f"WARNING: {note}")

    cap = cv2.VideoCapture(cfg["source"])
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source {cfg['source']!r}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["height"])

    common = dict(device=cfg["device"], imgsz=cfg["imgsz"], half=cfg["half"], iou=cfg["iou"], verbose=False)
    smoother = DecisionSmoother(window=cfg["smoothing_frames"])
    alerter = FailAlerter(alert_after=cfg["alert_after_seconds"])
    log_file, log_writer, log_path = open_alert_log(cfg["log_dir"])
    print(f"NO-JACKET alerts are logged to {log_path}")
    fps, last = 0.0, time.perf_counter()

    while True:
        grabbed, frame = cap.read()
        if not grabbed:
            break

        people = person_model.track(frame, persist=True, classes=[0], conf=cfg["person_conf"], **common)[0].boxes
        person_boxes = people.xyxy.tolist()
        track_ids = people.id.int().tolist() if people.id is not None else [None] * len(person_boxes)

        jacket_boxes = []
        if jacket_model:
            jacket_boxes = jacket_model.predict(frame, conf=cfg["jacket_conf"], **common)[0].boxes.xyxy.tolist()

        wearing = match_jackets(person_boxes, jacket_boxes, cfg["min_jacket_overlap"])
        decisions = [smoother.update(tid, w) for tid, w in zip(track_ids, wearing)]
        active = {tid for tid in track_ids if tid is not None}
        smoother.prune(active)

        now = time.monotonic()
        for tid, ok in zip(track_ids, decisions):
            seconds = alerter.update(tid, ok, now)
            if seconds is not None:
                log_writer.writerow([datetime.now().isoformat(timespec="seconds"), tid, round(seconds, 1)])
                log_file.flush()
                print(f"ALERT: ID {tid} without jacket for {seconds:.0f}s")
        alerter.prune(active)

        for box in jacket_boxes:
            draw_box(frame, box, JACKET_COLOR, thickness=1)
        for box, tid, ok in zip(person_boxes, track_ids, decisions):
            tag = f"ID {tid} " if tid is not None else ""
            status = "PASS" if ok else ("NO JACKET!" if alerter.is_alerting(tid) else "FAIL")
            draw_box(frame, box, PASS_COLOR if ok else FAIL_COLOR, f"{tag}{status}")

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6) if fps else 1 / max(now - last, 1e-6)
        last = now
        draw_header(frame, sum(decisions), len(decisions) - sum(decisions), fps, note)

        cv2.imshow("KOE Green Jacket Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    log_file.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
