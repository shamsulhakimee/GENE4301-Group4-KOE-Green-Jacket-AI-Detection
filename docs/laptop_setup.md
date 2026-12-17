# Laptop Setup, Training & Running Guide

For Lead A and Lead B. Reference laptop: **NVIDIA GeForce GTX 1650 (4 GB VRAM), Windows 11**.

## 1. Install

1. **NVIDIA driver**: install the latest GeForce/Studio driver. Check it with `nvidia-smi`, which should list the GTX 1650.
   You do **not** need to install the CUDA Toolkit separately, because the PyTorch wheels include the CUDA runtime.
2. **Python 3.10–3.13** (the reference laptop runs 3.13).
3. **PyTorch with CUDA**. Plain `pip install torch` on Windows gives the **CPU-only** build. Use the command from the
   selector at <https://pytorch.org/get-started/locally/> (Stable, Windows, Pip, Python, a CUDA version). For example:
   ```powershell
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
   ```
   The reference laptop currently has `torch 2.6.0+cu124`, which works.
4. **Project dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
5. **Check everything**:
   ```powershell
   python scripts/check_setup.py
   python -m pytest
   ```
   `check_setup.py` should report the GPU, a YOLOv8n timing on `device 0`, the webcam, and finish with `READY`.

## 2. Get the dataset

```powershell
$env:ROBOFLOW_API_KEY = "your-key"     # Roboflow > Settings > API Keys. Never commit it.
python scripts/download_dataset.py     # uses configs/dataset.yaml (workspace, project, version)
python scripts/download_dataset.py --version 2   # later dataset versions
```

The dataset lands in `data/koe-green-jacket-v<N>/`, which is git-ignored.

## 3. Train

```powershell
yolo detect train cfg=configs/train.yaml
```

- Output: `runs/koe_jacket/v1_yolov8n/`. `weights/best.pt` is the model to use, and `results.png` shows the training curves.
- Change `name:` in `train.yaml` for each new run (for example `v1_yolo11n`, `v2_yolov8n`) so runs don't overwrite each other.
- For the YOLO11n comparison, set `model: yolo11n.pt` and `name: v1_yolo11n`.
- Plug the laptop in and close other GPU-heavy apps while training.

**GTX 1650 notes**
- Training runs at `imgsz: 1280` because students at the back of the workshop are small in the CCTV view (see `docs/profiling.md`).
  `batch: 4` is the starting point for 4 GB VRAM. If you see `CUDA out of memory`, or epochs become very slow (Windows spills GPU memory into system RAM), use `batch: 2`.
- Ultralytics checks mixed precision (AMP) at startup. On the GTX 1650 it reports the check failed and trains in full precision instead. That is expected, and it means training uses more memory.
- Close other apps that use the GPU (browser, video calls) to free memory before training.
- `workers: 2` avoids Windows data-loader problems. If the GPU utilisation shown in `nvidia-smi` stays low, try 4.

## 4. Evaluate

```powershell
yolo detect val model=runs/koe_jacket/v1_yolov8n/weights/best.pt data=data/koe-green-jacket-v1/data.yaml split=test
```

Record **mAP50, precision and recall** from this output, together with the dataset version and run name. These are the only accuracy
numbers that go into the README Targets table and the reports.

## 5. Install the model and run the app

```powershell
copy runs\koe_jacket\v1_yolov8n\weights\best.pt models\koe_jacket_best.pt
python scripts/run_detector.py
```

- Press **q** to quit.
- `--source 1` selects another webcam, and `--source video.mp4` replays a recording.
- `--source video.mp4 --save runs/result.mp4` also saves the video with the boxes and confidence drawn on it (no sound).
  Add `--stride 3` to process every 3rd frame, which is about 3x faster. Both options work with video files only.
- `--imgsz 640` is faster for close-up webcam use or a CPU-only laptop. Keep the default 1280 for the whole-workshop view.
- The percentage on a person box is the confidence that it's a person. Jacket confidence is shown on the jacket box.
- Before the jacket model exists, the app still runs with person detection only (everyone shows FAIL).

## 6. Tuning (configs/detector.yaml)

| Symptom | Change |
| :--- | :--- |
| Green T-shirts get PASS | Raise `jacket_conf` (for example 0.60), then add those images to the next dataset version as hard negatives |
| People in the jacket get FAIL | Lower `jacket_conf` (for example 0.40); check the jacket is visible from the camera angle |
| Labels flicker between PASS and FAIL | Raise `smoothing_frames` |
| PASS/FAIL reacts too slowly | Lower `smoothing_frames` |
| A jacket counts for the wrong person in a group | Raise `min_jacket_overlap` |
| Students at the back not detected | Keep `imgsz: 1280`; lower `person_conf` slightly; reduce camera tilt; consider a second camera |
| Short FAILs while a student turns away or is hidden | Raise `smoothing_frames`; alerts should only fire after `alert_after_seconds` |
| Low FPS | A few FPS is enough for room monitoring. If it drops below ~2, check mains power and close other GPU apps. FP16 (`half`) gave no speed-up on the GTX 1650 |

## 7. Troubleshooting

| Problem | Fix |
| :--- | :--- |
| `check_setup.py` says CUDA not found | PyTorch is the CPU build. Reinstall with the CUDA index URL (step 1.3) |
| Webcam won't open | Close other apps using it (Teams, Zoom, Camera); try `--source 1` |
| Webcam disconnects on a long cable | Use an active (powered) USB extension for a high-mounted camera |
| Rolling dark bands in the image | Set the webcam's power-line frequency to 50 Hz (fluorescent flicker) |
| `No module named 'lap'` | `pip install -r requirements.txt` (needed for person tracking) |
| Training very slow | Confirm `device: 0` and that `nvidia-smi` shows Python using the GPU |
