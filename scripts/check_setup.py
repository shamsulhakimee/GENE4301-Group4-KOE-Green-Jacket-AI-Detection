"""
Check that this laptop is ready to train and run the KOE Green Jacket detector:
CUDA GPU visible to PyTorch, Ultralytics installed, GPU inference works, webcam opens.

Usage:  python scripts/check_setup.py [--camera 0]
"""

import argparse
import time

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0, help="Webcam index to test")
    args = parser.parse_args()

    ok = True
    print(f"PyTorch      {torch.__version__}")
    print(f"Ultralytics  {ultralytics.__version__}")

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"CUDA GPU     {props.name} ({props.total_memory / 1024**3:.1f} GB)")
    else:
        ok = False
        print("CUDA GPU     NOT FOUND — PyTorch is the CPU-only build or the NVIDIA driver is missing.")
        print("             Reinstall PyTorch with CUDA (see docs/laptop_setup.md).")

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO("yolov8n.pt")
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    model.predict(frame, device=device, verbose=False)  # warm-up
    start = time.perf_counter()
    runs = 20
    for _ in range(runs):
        model.predict(frame, device=device, verbose=False)
    ms = (time.perf_counter() - start) / runs * 1000
    print(f"Inference    YOLOv8n on {device}: {ms:.1f} ms/frame (~{1000 / ms:.0f} FPS, one model, blank frame)")

    cap = cv2.VideoCapture(args.camera)
    grabbed, img = cap.read() if cap.isOpened() else (False, None)
    cap.release()
    if grabbed:
        print(f"Webcam       index {args.camera} OK ({img.shape[1]}x{img.shape[0]})")
    else:
        ok = False
        print(f"Webcam       index {args.camera} could not be opened — try --camera 1")

    print("\nREADY" if ok else "\nNOT READY — fix the items above")


if __name__ == "__main__":
    main()
