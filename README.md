# KOE Green Jacket PPE Detection System
### Real-time workshop-entrance PPE check, running locally on a laptop GPU

[![Model: YOLOv8n](https://img.shields.io/badge/Model-YOLOv8n%20%7C%20YOLO11n-2563eb.svg)](https://github.com/ultralytics/ultralytics)
[![Runtime: CUDA](https://img.shields.io/badge/Runtime-Laptop%20NVIDIA%20GPU%20(CUDA)-16a34a.svg)](https://pytorch.org/get-started/locally/)
[![Labelling: Roboflow](https://img.shields.io/badge/Labelling-Roboflow-7c3aed.svg)](https://roboflow.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569.svg)](LICENSE)

---

## Summary

Students entering KOE (Kulliyyah of Engineering) workshops and labs must wear the **KOE Green Jacket**, the department's mandatory workshop jacket. This project builds an AI system that watches the entrance through a USB webcam and marks every person in view as **PASS** (wearing the jacket) or **FAIL** (not wearing it), in real time.

Everything runs **locally on a laptop with an NVIDIA GPU**. No cloud service and no extra hardware are needed. The model is also trained on the same laptop.

**Development laptop:** NVIDIA GeForce GTX 1650 (4 GB VRAM), Windows 11, PyTorch with CUDA.

### How it decides PASS / FAIL

Two YOLO models run on every frame:

1. **Person detector**: a standard YOLOv8n pretrained on COCO. It finds and tracks every person and needs no training from us.
2. **Jacket detector**: a YOLOv8n that we train on one class, `KOE_Green_Jacket`.

A person is **PASS** when a detected jacket lies inside their body box, otherwise **FAIL**. To stop the label flickering, the decision is a majority vote over the last 10 frames for each tracked person.

This design means the dataset team only draws boxes around jackets. A jacket-only model on its own could not flag people *without* a jacket, because there would be nothing to detect.

![Runtime pipeline](docs/figures/system_flowchart.png)

### Targets

These are **targets, not results**. The "Measured" column is filled in only from real test runs (see [How results are measured](#how-results-are-measured)).

| Metric | Target | Minimum acceptable | Measured | How it is measured |
| :--- | :---: | :---: | :---: | :--- |
| Jacket detector mAP@0.5 | ≥ 0.90 | ≥ 0.85 | — | `yolo detect val ... split=test` on the held-out test set |
| Jacket detector precision | ≥ 0.90 | ≥ 0.85 | — | same command |
| Jacket detector recall | ≥ 0.90 | ≥ 0.85 | — | same command |
| Correct PASS/FAIL decisions at the entrance | ≥ 90% | ≥ 85% | — | scripted entrance trials (see [Testing](#entrance-trials)) |
| Green-shirt false PASS rate | ≤ 5% | ≤ 10% | — | entrance trials with people in plain green clothing |
| End-to-end speed on the GTX 1650 (both models) | ≥ 20 FPS | ≥ 12 FPS | — | FPS counter in `run_detector.py` |
| People handled at once | 5 | 3 | — | group entrance trials |

---

## Team & Responsibilities

Five members. **Two co-leads** build the system; the **three members** handle data collection, labelling and paperwork, so they don't need any AI background.

| Role | Person | Main responsibilities |
| :--- | :--- | :--- |
| **Lead A — Project Lead** | *(name)* | Detection application (webcam loop, person tracking, PASS/FAIL rule, display, logging), integration, schedule |
| **Lead B — Co-Lead** | *(name)* | Laptop CUDA environment, model training and evaluation, threshold tuning, YOLO11n comparison |
| **Member 1 — Capture Lead** | *(name)* | On-site photo capture at the entrance, uploading to Roboflow, helps with labelling |
| **Member 2 — Labelling Lead** | *(name)* | Roboflow project, bounding boxes, collecting hard negatives, dataset version export |
| **Member 3 — Paperwork Lead** | *(name)* | Proposal, bi-weekly reports, slide decks, final report; labels images when no paperwork is due |

The Lead A / Lead B split is a suggested division of the system work. Both leads review each other's work and share planning, dataset QA spot-checks and supervising the members.

### RACI matrix

| Work package | Lead A | Lead B | Member 1 | Member 2 | Member 3 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Project plan & schedule | **A/R** | R | I | I | C |
| Proposal, bi-weekly reports, slides | A | C | I | I | **R** |
| Camera position & test shots | **A/R** | R | R | I | I |
| Privacy notice / consent for photos | A | C | R | I | **R** |
| On-site photo capture | A | I | **R** | C | C |
| Hard-negative collection | I | A | C | **R** | C |
| Roboflow labelling | I | A | R | **R** | R |
| Label QA spot-checks | R | **A/R** | I | C | I |
| Dataset version freeze & export | I | A | C | **R** | I |
| Laptop CUDA environment | C | **A/R** | I | I | I |
| Model training & evaluation | C | **A/R** | I | I | I |
| Detection application | **A/R** | C | I | I | I |
| Threshold tuning | R | **A/R** | I | I | I |
| Entrance trials | **A/R** | R | R | R | C |
| Final report & showcase | A | R | C | C | **R** |

*R = Responsible, A = Accountable, C = Consulted, I = Informed.*

---

## Model Choice: YOLOv8n (baseline), with YOLO11n as a comparison

Both are small, fast Ultralytics models that train and run with the same code on a CUDA laptop. Switching between them is a one-line change in [configs/train.yaml](configs/train.yaml).

| Model | Params | FLOPs (640) | COCO mAP50-95 (Ultralytics published) |
| :--- | :---: | :---: | :---: |
| YOLOv8n | 3.2 M | 8.7 G | 37.3 |
| YOLO11n | 2.6 M | 6.5 G | 39.5 |

- **YOLOv8n is the baseline** because it is the most widely used and documented, so problems are easy to search for.
- **YOLO11n is trained as a second run** once Dataset V1 exists. Whichever scores higher on **our** test set is used. COCO numbers don't tell us which is better at recognising one specific jacket.
- "Nano" models are the right size for a 4 GB GPU running two models at once. Larger models (`s`, `m`) can be tried later if the nano model's accuracy falls short and the frame rate allows.

---

## Work Breakdown Structure

![Work Breakdown Structure](docs/figures/wbs_structure.png)

---

## 14-Week Schedule

Week 1 starts **1 Oct 2026**. Weeks 9–14 are a busy period for the team (other course projects, quizzes, exams). The plan therefore gets a **working system by the end of Week 6**, and keeps the second half for improvement and paperwork only.

![Gantt chart](docs/figures/gantt_chart.png)

| Milestone | Deliverable | Planned (end of week) | Actual | Owner |
| :---: | :--- | :---: | :---: | :---: |
| **M1** | Dataset V1 frozen and exported from Roboflow | Week 4 | — | Member 2 |
| **M2** | First working demo: trained jacket model running in the webcam app on the laptop | Week 6 | — | Lead A + Lead B |
| **M3** | Entrance trials completed and results recorded | Week 8 | — | Whole team |
| **M4** | Model V2 trained on Dataset V2 (with failure cases added) | Week 11 | — | Lead B |
| **M5** | Final report, slides and showcase | Week 14 | — | Whole team |

**Critical path:** camera position → photo capture → labelling → Dataset V1 → training → integration → entrance trials.

**Fallback rule:** if Dataset V1 is late, Lead B starts training anyway on whatever is labelled (≥ 250 images) so M2 doesn't slip. The webcam app doesn't wait for the dataset either: it runs with the person detector alone (everyone shows FAIL) from Week 2.

---

## Dataset Protocol

Full beginner instructions: [notebooks/DATASET_TEAM_GUIDE.ipynb](notebooks/DATASET_TEAM_GUIDE.ipynb). Settings: [configs/dataset.yaml](configs/dataset.yaml).

**Before any capture:**
- The leads fix the **camera position** (height, angle, which entrance). Training photos must look like what the deployed camera sees.
- Photos must be taken **with the same webcam** that will be used at the entrance.
- People photographed must know what the photos are for and agree to them. Use the privacy notice prepared by Member 3, and keep photos inside the team's Roboflow workspace only.

**Dataset V1 targets (raw images, before augmentation):**

| Type | What | Target | Labelled? |
| :--- | :--- | :---: | :--- |
| Positive | At least one person wearing the KOE Green Jacket. Vary angle (front/side/back), distance (1–6 m), lighting, groups of 2–5, partial occlusion | **400+** | Box around every jacket |
| Hard negative | Plain green T-shirts, polos, hoodies, olive/army jackets | **100+** | No boxes |
| Other negative | Other jackets, lab coats, casual clothes, empty entrance | **140+** | No boxes |

At least **15 different people** must appear in the positives, so the model learns the jacket and not particular faces or bodies.

**Labelling rule:** one class (`KOE_Green_Jacket`) and a tight box around each visible jacket. Images with no jacket are uploaded with **no boxes**.

**Split:** 70% train / 20% valid / 10% test, generated in Roboflow. Photos from the same short burst should stay in the same split, because near-identical frames across splits make test scores look better than they are.

**Augmentation is not done in Roboflow.** Ultralytics applies it on the fly during training (flip, brightness, scale, mosaic, small hue shift). That keeps a single place to tune it: [configs/train.yaml](configs/train.yaml).

---

## Training (on the laptop GPU)

Details and troubleshooting: [docs/laptop_setup.md](docs/laptop_setup.md) and [notebooks/LEADS_GUIDE.ipynb](notebooks/LEADS_GUIDE.ipynb).

```powershell
# 1. Download the labelled dataset from Roboflow (API key from Roboflow > Settings)
$env:ROBOFLOW_API_KEY = "your-key"
python scripts/download_dataset.py

# 2. Train (settings in configs/train.yaml; batch 8 fits the GTX 1650's 4 GB)
yolo detect train cfg=configs/train.yaml

# 3. Measure on the held-out test set (these numbers go in the Targets table)
yolo detect val model=runs/koe_jacket/v1_yolov8n/weights/best.pt data=data/koe-green-jacket-v1/data.yaml split=test

# 4. Install the model for the app
copy runs\koe_jacket\v1_yolov8n\weights\best.pt models\koe_jacket_best.pt
```

Google Colab remains a fallback if the laptop is needed for something else during a long training run. The same `train.yaml` settings apply, with a larger `batch`.

## Running the detector

```powershell
python scripts/check_setup.py      # confirms CUDA GPU, Ultralytics and the webcam
python scripts/run_detector.py     # live PASS/FAIL window; press q to quit
python scripts/run_detector.py --source recording.mp4   # replay a recorded video
```

Thresholds (jacket confidence, overlap rule, smoothing) are in [configs/detector.yaml](configs/detector.yaml).

---

## How results are measured

No number goes into a report, the slides or the Targets table unless it comes from one of these:

1. **Detector accuracy**: the `yolo detect val ... split=test` output on the held-out test split (mAP@0.5, precision, recall). Record the dataset version and the model run name with it.
2. **Speed**: the FPS shown by `run_detector.py` on the GTX 1650 at the entrance, with the laptop on mains power.
3. <a id="entrance-trials"></a>**Entrance trials**: a written test script run at the real entrance. For example: 10 single walk-ins with the jacket, 10 without, 10 in plain green shirts, 5 groups of 2–5 mixed. Each trial is recorded as correct/incorrect for every person. Optionally, keep the video so trials can be replayed with `--source`.

---

## Risk Register

| ID | Risk | Likelihood | Impact | Mitigation | Owner |
| :---: | :--- | :---: | :---: | :--- | :---: |
| R1 | Plain green clothing detected as the jacket (false PASS) | High | High | 100+ hard negatives; keep hue augmentation small; raise `jacket_conf`; add trial failures to Dataset V2 | Lead B, Member 2 |
| R2 | Dataset V1 late (Week 4 freeze) | Med | High | Weekly image-count check; fallback rule (train on ≥ 250 images) | Lead A, Member 2 |
| R3 | Students partly hidden behind others in groups | High | Med | Group and occlusion photos in the dataset; per-person smoothing | Lead A |
| R4 | Jacket hidden by a backpack, or worn open | Med | Med | Capture these cases; define the rule (what counts as "wearing") with the workshop staff | Leads |
| R5 | Dim lighting or backlight at the entrance | Med | Med | Capture at different times of day; brightness augmentation | Member 1 |
| R6 | 4 GB GPU memory limits training batch size / speed | Med | Low | `batch: 8` (4 if out of memory); nano models; Colab fallback | Lead B |
| R7 | Laptop slows down on battery or when hot | Med | Med | Run on mains power with the High-performance power plan; check FPS during trials | Lead A |
| R8 | Photos of students raise privacy concerns | Med | High | Consent/notice before capture; dataset kept in the team workspace; the app stores no images by default | Member 3, Leads |
| R9 | Test-set scores look better than real use (near-duplicate photos across splits) | Med | Med | Keep bursts in one split; trust entrance trials over test mAP | Lead B |

---

## Repository Layout

```
GENE_ProjectAI/
├── README.md                    # This plan
├── requirements.txt             # Python dependencies (install CUDA PyTorch first — see docs/laptop_setup.md)
├── pytest.ini
├── configs/
│   ├── train.yaml               # Ultralytics training settings (GTX 1650-friendly)
│   ├── detector.yaml            # Runtime settings for the webcam app
│   └── dataset.yaml             # Roboflow project, targets, split
├── scripts/
│   ├── check_setup.py           # Verify GPU / CUDA / webcam
│   ├── download_dataset.py      # Pull a dataset version from Roboflow
│   ├── run_detector.py          # Live PASS/FAIL webcam app
│   ├── compliance.py            # Jacket-to-person matching + smoothing (unit-tested)
│   └── generate_charts.py       # Rebuilds docs/figures/
├── tests/
│   └── test_compliance.py
├── notebooks/
│   ├── LEADS_GUIDE.ipynb        # Lead A & B: setup, training, evaluation, app, tuning
│   ├── DATASET_TEAM_GUIDE.ipynb # Members 1–3: capture & labelling (beginner friendly)
│   └── PAPERWORK_GUIDE.ipynb    # Member 3 (+ all): proposal, reports, slides, final report
├── docs/
│   ├── laptop_setup.md          # Install, train, run, troubleshoot on the laptop
│   └── figures/                 # Gantt, WBS, pipeline diagrams
├── data/                        # (git-ignored) downloaded datasets
├── models/                      # (git-ignored) trained weights used by the app
└── runs/                        # (git-ignored) training outputs
```

## Quickstart

```powershell
git clone <repo-url>
cd GENE_ProjectAI
# Install PyTorch with CUDA first (docs/laptop_setup.md), then:
pip install -r requirements.txt
python scripts/check_setup.py
python -m pytest
python scripts/run_detector.py
```

## Attributions
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics): detection models, training and tracking
- [Roboflow](https://roboflow.com/): labelling and dataset versioning
- Kulliyyah of Engineering (KOE) workshop safety requirements
