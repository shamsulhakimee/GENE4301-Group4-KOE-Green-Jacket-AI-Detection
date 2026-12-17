# KOE Green Jacket Detection

A YOLO26m model that finds the KOE (Kulliyyah of Engineering) green workshop jacket, and a webcam app that shows who is wearing one and who isn't. GENE4301, Group 4.

<img src="docs/jacket_reference.jpg" alt="The KOE green jacket" width="220">

## How it works

```mermaid
flowchart LR
    A[Webcam or video] --> B[Person model<br>YOLO26m, COCO]
    A --> C[Jacket model<br>YOLO26m, ours]
    B --> D[Match jackets<br>to people]
    C --> D
    D --> E[Majority vote per person<br>last 15 frames]
    E --> F[Jacket / No jacket<br>and counts]
    E --> G[Alert after 10 s<br>without a jacket]
```

The jacket model only knows what a jacket looks like, so it can't point out someone without one. A second, pretrained model finds the people. A person counts as wearing a jacket when at least half of a detected jacket box lies inside their box.

A jacket with no person box around it still counts as a wearer, because the person model misses people in crowds.

## Results

### Per person

How often the app is right about a person, measured with `scripts/evaluate_system.py` on the 35 held-out test images:

| | Correct |
| :--- | :---: |
| All people found | 227 of 241 (94.2%) |
| Wearing a jacket | 98 of 110 (89.1%) |
| Not wearing a jacket | 129 of 131 (98.5%) |

People the person model misses aren't counted. Of the 131 people without a jacket, 119 are in photos where nobody wears one, so rooms with a mix of both have barely been tested.

### Jacket model

Measured on the 35 held-out test images (21 with jackets, 14 without, 252 labelled jackets) at image size 832:

| mAP50 | mAP50-95 | Precision | Recall |
| :---: | :---: | :---: | :---: |
| 0.614 | 0.339 | 0.663 | 0.602 |

These are the Colab figures from the training notebook. Re-running the test on the GTX 1650 laptop gave 0.617 / 0.341 / 0.663 / 0.600.

**Speed:** about 13 FPS with both models on an NVIDIA GTX 1650 (4 GB), measured on a 1280x720 video file.

![Training curves](docs/results/results.svg)

The [precision-recall curve](docs/results/BoxPR_curve.svg), [F1 curve](docs/results/BoxF1_curve.svg) and [confusion matrix](docs/results/confusion_matrix.svg) are for the 18 validation images, not the test set.

### Limits

- The model misses about 4 in 10 labelled jackets. Don't rely on it as the only safety check.
- The dataset is small: 109 different photos with jackets and 69 without. With 18 validation and 35 test images, the scores are rough estimates.
- Several test images are artificially blurred copies made by Roboflow, which makes the test harder than normal photos.
- The alerts have only been tested on simulated video made from test photos, not in a real workshop session.
- Other teal clothing can be mistaken for the jacket. One test photo has a black and teal shirt that gets a score of about 0.8.
- A jacket hung on a chair can be counted as a wearer.

## Setup

Needs Python 3.10 or newer. An NVIDIA GPU is strongly recommended. Tested on Windows 11 with Python 3.13, PyTorch 2.6.0 (CUDA 12.4) and Ultralytics 8.4.9.

```powershell
git clone https://github.com/shamsulhakimee/GENE4301-Group4-KOE-Green-Jacket-AI-Detection.git
cd GENE4301-Group4-KOE-Green-Jacket-AI-Detection

# PyTorch with CUDA first. Plain "pip install torch" on Windows has no GPU support.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

python scripts/check_setup.py    # checks the GPU, the jacket model and the webcam
```

## Run

```powershell
python scripts/run_detector.py                        # webcam
python scripts/run_detector.py --source 1             # another webcam
python scripts/run_detector.py --source video.mp4     # video file

# Save the result as a video. --stride 3 uses every 3rd frame, so it finishes faster
python scripts/run_detector.py --source video.mp4 --save runs/result.mp4 --stride 3
```

Green boxes mark the jackets and are always shown. Keys:

- **n** switches the red boxes on people without a jacket on or off. They start off; set `show_no_jacket: true` to start with them on. The counts at the top are always shown.
- **q** quits.

**Alerts:** someone without a jacket for 10 seconds raises one alert. It's added to `logs/alerts_YYYYMMDD.csv` with the time, track number and seconds. No images are stored. With the red boxes on, that person's label changes to **NO JACKET!**

The person model (`yolo26m.pt`, 42 MB) downloads on the first run.

Settings are in [configs/detector.yaml](configs/detector.yaml):

| Problem | Change |
| :--- | :--- |
| Other green clothing is detected as a jacket | Raise `jacket_conf` |
| Jackets are missed | Lower `jacket_conf` |
| Labels flicker | Raise `smoothing_frames` |
| Alerts come too early or too late | Change `alert_after_seconds` |
| Too slow | Set `person_model` to `models/yolo26s.pt` (misses more people), or lower `imgsz` to 640 (not tested for accuracy) |

## Training

The model was trained on Google Colab (A100) with [notebooks/train_yolo26m_colab.ipynb](notebooks/train_yolo26m_colab.ipynb). It starts from COCO-pretrained `yolo26m.pt`, with image size 832 and batch 16. Training stopped early after 96 epochs, and the best epoch was 46. The full settings are in [args.yaml](docs/results/args.yaml) and the per-epoch log is in [results.csv](docs/results/results.csv).

### Dataset

One class, `green_jacket`. It was merged from two Roboflow projects plus a folder of photos without jackets. Copies of the same photo were kept in the same split.

| Split | Images | With jackets | Without | Labelled jackets |
| :--- | :---: | :---: | :---: | :---: |
| Train | 241 | 193 | 48 | 2,402 |
| Validation | 18 | 11 | 7 | 105 |
| Test | 35 | 21 | 14 | 252 |

The 193 training images with jackets are augmented copies of 77 photos.

**The dataset isn't in this repo because the photos show students' faces.** The output photos were removed from the notebook for the same reason. If you have the dataset, unzip it to `data/green_jacket_dataset/` and repeat the tests with:

```powershell
yolo detect val model=models/koe_jacket_best.pt data=data/green_jacket_dataset/data.yaml split=test imgsz=832

python scripts/check_dataset.py                        # checks labels and counts
python scripts/evaluate_system.py --save-errors errors # accuracy per person, and images of the mistakes
```

## Files

```
configs/detector.yaml                 App settings
docs/results/                         Training curves, log and settings
models/koe_jacket_best.pt             Final jacket model
notebooks/train_yolo26m_colab.ipynb   Training and evaluation
scripts/run_detector.py               Webcam app
scripts/compliance.py                 Jacket-to-person matching, smoothing and alerts
scripts/evaluate_system.py            Accuracy per person on the test images
scripts/check_dataset.py              Dataset check
scripts/check_setup.py                GPU, model and webcam check
tests/                                Unit tests (python -m pytest)
```

## Licence

The code in this repo is under the [MIT License](LICENSE). Ultralytics YOLO, including the pretrained weights our model was trained from, is licensed under [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE).
