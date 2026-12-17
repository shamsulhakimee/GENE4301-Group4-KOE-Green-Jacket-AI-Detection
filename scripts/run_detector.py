"""
KOE Green Jacket detector — live webcam PASS/FAIL check on the laptop GPU.

Two models run on every frame:
  * person model (COCO-pretrained YOLOv8n) finds and tracks every person
  * jacket model (our trained YOLOv8n) finds KOE Green Jackets
A person is PASS when a jacket lies inside their box, otherwise FAIL.
Every box shows its model's confidence: person boxes the person model's, jacket boxes the jacket model's.

If the jacket model file doesn't exist yet, the app still runs with person
detection only (everyone shows FAIL) so the pipeline can be built early.

Usage:  python scripts/run_detector.py [--config configs/detector.yaml] [--source 0|video.mp4] [--imgsz 640]
        python scripts/run_detector.py --source video.mp4 --save runs/result.mp4 --stride 3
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
HEADER_HEIGHT = 44


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=ROOT / "configs" / "detector.yaml")
    parser.add_argument("--source", help="Webcam index or video file (overrides config)")
    parser.add_argument("--imgsz", type=int, help="Inference size (overrides config); 640 is faster for close-up webcam use")
    parser.add_argument("--save", type=Path, help="Write the annotated result to this .mp4 (video files only)")
    parser.add_argument("--stride", type=int, default=1, help="Process every Nth frame of a video file (3 = about 3x faster)")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be 1 or more")
    return args


def open_video_writer(path, source, fps, frame):
    path = path.resolve()
    if path == Path(source).resolve():
        raise SystemExit("--save must not be the same file as --source")
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise SystemExit(f"Could not write video to {path}")
    return writer


def load_config(args):
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.source is not None:
        cfg["source"] = args.source
    if args.imgsz is not None:
        cfg["imgsz"] = args.imgsz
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
        # Label sits above the box, or just inside it when the header would cover it (person close to the camera)
        bottom = max(y1, HEADER_HEIGHT + th + 10)
        left = max(0, min(x1, frame.shape[1] - tw - 8))  # keep the confidence readable at the right edge
        cv2.rectangle(frame, (left, bottom - th - 10), (left + tw + 8, bottom), color, -1)
        cv2.putText(frame, label, (left + 4, bottom - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def draw_header(frame, n_pass, n_fail, fps, note):
    w = frame.shape[1]
    cv2.rectangle(frame, (0, 0), (w, HEADER_HEIGHT), BAR_COLOR, -1)
    cv2.putText(frame, "KOE GREEN JACKET CHECK", (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"PASS {n_pass}", (330, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.7, PASS_COLOR, 2)
    cv2.putText(frame, f"FAIL {n_fail}", (440, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.7, FAIL_COLOR, 2)
    cv2.putText(frame, f"{fps:.1f} FPS", (w - 130, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if note:
        cv2.putText(frame, note, (14, frame.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)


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
    is_file = not isinstance(cfg["source"], int)
    if not is_file and (args.save or args.stride > 1):
        raise SystemExit("--save and --stride only work with a video file (--source video.mp4)")

    person_model = YOLO(cfg["person_model"])
    jacket_path = ROOT / cfg["jacket_model"]
    jacket_model = YOLO(str(jacket_path)) if jacket_path.exists() else None
    note = None if jacket_model else f"No jacket model at {cfg['jacket_model']} - person detection only"
    if note:
        print(f"WARNING: {note}")

    cap = cv2.VideoCapture(cfg["source"])
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source {cfg['source']!r}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["height"])

    common = dict(device=cfg["device"], imgsz=cfg["imgsz"], iou=cfg["iou"], verbose=False)
    if cfg["device"] != "cpu":
        common["half"] = cfg["half"]  # GPU-only option; passing it on CPU prints a deprecation warning every frame
    smoother = DecisionSmoother(window=cfg["smoothing_frames"])
    alerter = FailAlerter(alert_after=cfg["alert_after_seconds"])
    log_file, log_writer, log_path = open_alert_log(cfg["log_dir"])
    print(f"NO-JACKET alerts are logged to {log_path}")
    fps, last = 0.0, time.perf_counter()
    video_fps = (cap.get(cv2.CAP_PROP_FPS) or 30.0) if is_file else None
    video_writer, frame_index = None, 0

    while True:
        grabbed, frame = cap.read()
        if not grabbed:
            break
        frame_index += 1
        if is_file and (frame_index - 1) % args.stride:
            continue

        people = person_model.track(frame, persist=True, classes=[0], conf=cfg["person_conf"], **common)[0].boxes
        person_boxes = people.xyxy.tolist()
        person_confs = people.conf.tolist()
        track_ids = people.id.int().tolist() if people.id is not None else [None] * len(person_boxes)

        jacket_boxes, jacket_confs = [], []
        if jacket_model:
            jackets = jacket_model.predict(frame, conf=cfg["jacket_conf"], **common)[0].boxes
            jacket_boxes, jacket_confs = jackets.xyxy.tolist(), jackets.conf.tolist()

        wearing = match_jackets(person_boxes, jacket_boxes, cfg["min_jacket_overlap"])
        decisions = [smoother.update(tid, w) for tid, w in zip(track_ids, wearing)]
        active = {tid for tid in track_ids if tid is not None}
        smoother.prune(active)

        # Files use the video's own clock, so alert times don't depend on how fast this laptop processes it
        now = (frame_index - 1) / video_fps if is_file else time.monotonic()
        for tid, ok in zip(track_ids, decisions):
            seconds = alerter.update(tid, ok, now)
            if seconds is not None:
                log_writer.writerow([datetime.now().isoformat(timespec="seconds"), tid, round(seconds, 1)])
                log_file.flush()
                print(f"ALERT: ID {tid} without jacket for {seconds:.0f}s")
        alerter.prune(active)

        for box, conf in zip(jacket_boxes, jacket_confs):
            draw_box(frame, box, JACKET_COLOR, f"jacket {conf:.0%}")
        for box, conf, tid, ok in zip(person_boxes, person_confs, track_ids, decisions):
            tag = f"ID {tid} " if tid is not None else ""
            status = "PASS" if ok else ("NO JACKET!" if alerter.is_alerting(tid) else "FAIL")
            draw_box(frame, box, PASS_COLOR if ok else FAIL_COLOR, f"{tag}{status} | person {conf:.0%}")

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6) if fps else 1 / max(now - last, 1e-6)
        last = now
        draw_header(frame, sum(decisions), len(decisions) - sum(decisions), fps, note)

        if args.save:
            if video_writer is None:
                video_writer = open_video_writer(args.save, cfg["source"], video_fps / args.stride, frame)
            video_writer.write(frame)

        cv2.imshow("KOE Green Jacket Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if video_writer is not None:
        video_writer.release()
        print(f"Saved {args.save.resolve()}")
    log_file.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
