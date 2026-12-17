"""
Check that this computer is ready to run the KOE green jacket detector:
CUDA GPU visible to PyTorch, jacket model loads and runs, webcam opens.

Usage:  python scripts/check_setup.py [--camera 0]
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

MODEL = Path(__file__).resolve().parent.parent / "models" / "koe_jacket_best.pt"
IMGSZ = 832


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
        print("CUDA GPU     NOT FOUND: PyTorch is the CPU-only build or the NVIDIA driver is missing.")
        print("             Reinstall PyTorch with CUDA (see Setup in README.md).")

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(MODEL))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    model.predict(frame, device=device, imgsz=IMGSZ, verbose=False)  # warm-up
    start = time.perf_counter()
    runs = 20
    for _ in range(runs):
        model.predict(frame, device=device, imgsz=IMGSZ, verbose=False)
    ms = (time.perf_counter() - start) / runs * 1000
    print(f"Inference    jacket model on {device}: {ms:.1f} ms/frame (~{1000 / ms:.0f} FPS, jacket model only, blank frame)")

    cap = cv2.VideoCapture(args.camera)
    grabbed, img = cap.read() if cap.isOpened() else (False, None)
    cap.release()
    if grabbed:
        print(f"Webcam       index {args.camera} OK ({img.shape[1]}x{img.shape[0]})")
    else:
        ok = False
        print(f"Webcam       index {args.camera} could not be opened, try --camera 1")

    print("\nREADY" if ok else "\nNOT READY: fix the items above")


if __name__ == "__main__":
    main()
