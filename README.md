# KOE Green Jacket PPE Detection System
### Real-time PPE monitoring of the whole workshop (CCTV view), running locally on a laptop GPU

[![Model: YOLOv8n](https://img.shields.io/badge/Model-YOLOv8n%20%7C%20YOLO11n-2563eb.svg)](https://github.com/ultralytics/ultralytics)
[![Runtime: CUDA](https://img.shields.io/badge/Runtime-Laptop%20NVIDIA%20GPU%20(CUDA)-16a34a.svg)](https://pytorch.org/get-started/locally/)
[![Labelling: Roboflow](https://img.shields.io/badge/Labelling-Roboflow-7c3aed.svg)](https://roboflow.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569.svg)](LICENSE)

---

## Summary

Students entering KOE (Kulliyyah of Engineering) workshops and labs must wear the **KOE Green Jacket**, the department's mandatory workshop jacket. This project builds an AI system that watches the **whole workshop from a CCTV-style camera position**: high up, looking across the room. It marks every student in view as **PASS** (wearing the jacket) or **FAIL** (not wearing it), continuously throughout the session. Students who take the jacket off after entering are caught too, which a camera at the door would miss.

Everything runs **locally on a laptop with an NVIDIA GPU**, connected to a USB webcam mounted in the workshop. No cloud service and no extra hardware are needed. The model is also trained on the same laptop.

**Development laptop:** NVIDIA GeForce GTX 1650 (4 GB VRAM), Windows 11, PyTorch with CUDA.

**Site & object profile:** [docs/profiling.md](docs/profiling.md) covers the lighting (fluorescent + daylight), camera mounting and coverage calculations, the jacket's measured colour (teal green, hue ≈ 178°, no reflective strips) and the expected occlusions.

### How it decides PASS / FAIL

Two YOLO models run on every frame:

1. **Person detector**: a standard YOLOv8n pretrained on COCO. It finds and tracks every person and needs no training from us.
2. **Jacket detector**: a YOLOv8n that we train on one class, `KOE_Green_Jacket`.

A person is **PASS** when a detected jacket lies inside their body box, otherwise **FAIL**. To stop the label flickering, the decision is a majority vote over the last 15 frames for each tracked person.

**Planned (Lead A, Weeks 9–12):** a student who stays FAIL for more than 10 seconds raises a **NO-JACKET alert** on screen, and the event is logged to a CSV file (time and track ID, no images). Brief FAILs, such as someone turning away or being hidden behind a machine, therefore don't trigger alerts.

Both models run at input size **1280**, because students at the back of the room are small in the frame (see [profiling](docs/profiling.md#14-camera-mounting-cctv-view)).

This design means the dataset team only draws boxes around jackets. A jacket-only model on its own could not flag people *without* a jacket, because there would be nothing to detect.

![Runtime pipeline](docs/figures/system_flowchart.png)

### Targets

These are **targets, not results**. The "Measured" column is filled in only from real test runs (see [How results are measured](#how-results-are-measured)).

| Metric | Target | Minimum acceptable | Measured | How it is measured |
| :--- | :---: | :---: | :---: | :--- |
| Jacket detector mAP@0.5 | ≥ 0.90 | ≥ 0.85 | — | `yolo detect val ... split=test` on the held-out test set |
| Jacket detector precision | ≥ 0.90 | ≥ 0.85 | — | same command |
| Jacket detector recall | ≥ 0.90 | ≥ 0.85 | — | same command |
| Correct PASS/FAIL status per student | ≥ 90% | ≥ 85% | — | workshop trial sessions (see [Testing](#workshop-trials)) |
| Teal / green clothing false PASS rate | ≤ 5% | ≤ 10% | — | trial sessions with students in teal and green clothing |
| No-jacket alert raised after jacket removed | ≤ 15 s | ≤ 30 s | — | timed in trial sessions |
| End-to-end speed on the GTX 1650 (both models, imgsz 1280) | ≥ 5 FPS | ≥ 2 FPS | — | FPS counter in `run_detector.py` (room monitoring doesn't need video-rate FPS) |
| Students covered | everyone in the workshop (class size: TBD) | everyone within the chosen camera's coverage | — | trial sessions; blind spots listed in profiling |

---

## Team & Responsibilities

Five members. **Two co-leads** build the system; the **three members** handle data collection, labelling and paperwork, so they don't need any AI background.

| Role | Person | Main responsibilities |
| :--- | :--- | :--- |
| **Lead A — Project Lead** | *(name)* | Monitoring application (video loop, person tracking, PASS/FAIL rule, no-jacket alerts, logging), camera installation, integration, schedule |
| **Lead B — Co-Lead** | *(name)* | Laptop CUDA environment, on-site colour profiling, model training and evaluation, threshold tuning, YOLO11n comparison |
| **Member 1 — Capture Lead** | *(name)* | Photo capture from the CCTV camera position in every lighting session, lux readings, uploading to Roboflow, helps with labelling |
| **Member 2 — Labelling Lead** | *(name)* | Roboflow project, bounding boxes, collecting hard negatives (teal/green clothing), dataset version export |
| **Member 3 — Paperwork Lead** | *(name)* | Proposal, monitoring approval request and student notice, bi-weekly reports, slide decks, final report; labels images when no paperwork is due |

The Lead A / Lead B split is a suggested division of the system work. Both leads review each other's work and share planning, dataset QA spot-checks and supervising the members.

### RACI matrix

| Work package | Lead A | Lead B | Member 1 | Member 2 | Member 3 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Project plan & schedule | **A/R** | R | I | I | C |
| Proposal, bi-weekly reports, slides | A | C | I | I | **R** |
| CCTV camera position & site profiling | **A/R** | R | R | I | I |
| Monitoring approval, student notice & photo consent | A | C | R | I | **R** |
| On-site photo capture (CCTV position) | A | I | **R** | C | C |
| Hard-negative collection | I | A | C | **R** | C |
| Roboflow labelling | I | A | R | **R** | R |
| Label QA spot-checks | R | **A/R** | I | C | I |
| Dataset version freeze & export | I | A | C | **R** | I |
| Laptop CUDA environment | C | **A/R** | I | I | I |
| Model training & evaluation | C | **A/R** | I | I | I |
| Detection application | **A/R** | C | I | I | I |
| Threshold tuning | R | **A/R** | I | I | I |
| Workshop trial sessions | **A/R** | R | R | R | C |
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
- "Nano" models are the right size for a 4 GB GPU running two models at once at input size 1280. Larger models (`s`, `m`) can be tried later if the nano model's accuracy falls short. Room monitoring only needs a few FPS, so there is speed to spare, but training memory is the limit.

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
| **M0** | CCTV camera position chosen, site profiling done, monitoring approved | Week 2 | — | Leads + Member 3 |
| **M2** | First working demo: trained jacket model running in the monitoring app on the laptop | Week 6 | — | Lead A + Lead B |
| **M3** | Workshop trial sessions completed and results recorded | Week 8 | — | Whole team |
| **M4** | Model V2 trained on Dataset V2 (with failure cases added) | Week 11 | — | Lead B |
| **M5** | Final report, slides and showcase | Week 14 | — | Whole team |

**Critical path:** monitoring approval + CCTV camera position → photo capture from that position → labelling → Dataset V1 → training → integration → workshop trials.

Today (21 Oct) is in Week 3. The camera position and approval (M0) are now the most urgent items, because every dataset photo must be taken from the final camera position.

**Fallback rule:** if Dataset V1 is late, Lead B starts training anyway on whatever is labelled (≥ 250 images) so M2 doesn't slip. The monitoring app doesn't wait for the dataset either: it runs with the person detector alone (everyone shows FAIL), so tracking and coverage can be tested at the workshop as soon as the camera is mounted.

---

## Dataset Protocol

Full beginner instructions: [notebooks/DATASET_TEAM_GUIDE.ipynb](notebooks/DATASET_TEAM_GUIDE.ipynb). Settings: [configs/dataset.yaml](configs/dataset.yaml).

**Before any capture:**
- The leads fix the **CCTV camera position** (corner or wall, height, tilt) following [docs/profiling.md](docs/profiling.md). Training photos must look like what the mounted camera sees.
- Photos are frames **from the mounted webcam itself**, at its final position and settings (1920×1080, power-line frequency 50 Hz).
- The workshop/department has approved the monitoring, and students have been told what the photos are for. Use the notice prepared by Member 3, and keep photos inside the team's Roboflow workspace only.

**Dataset V1 targets (raw images, before augmentation):**

| Type | What | Target | Labelled? |
| :--- | :--- | :---: | :--- |
| Positive | Workshop frames with at least one student wearing the jacket: standing, seated at benches, working at machines, facing away, near and far, jacket open/closed, in all 4 lighting sessions (morning, midday, afternoon, fluorescent only) | **400+** | Box around every jacket |
| Hard negative | **Teal, turquoise and emerald tops first** (they overlap the jacket's colour), then green T-shirts, polos, hoodies, olive jackets | **100+** | No boxes |
| Other negative | Students without the jacket, other jackets/lab coats, jacket hung on a chair with nobody wearing it, empty workshop | **140+** | No boxes on people; **box** any hung-up jacket (it's still a jacket; the matching rule decides who wears it) |

At least **15 different people** must appear in the positives, so the model learns the jacket and not particular faces or bodies.

**Labelling rule:** one class (`KOE_Green_Jacket`) and a tight box around each visible jacket. Images with no jacket are uploaded with **no boxes**.

**Split:** 70% train / 20% valid / 10% test, generated in Roboflow. A fixed camera produces many near-identical frames, so take frames **at least ~15 seconds apart** and keep each session's frames in the same split. Near-identical frames across splits make test scores look better than they are.

**Augmentation is not done in Roboflow.** Ultralytics applies it on the fly during training (flip, brightness, scale, mosaic, small hue shift). That keeps a single place to tune it: [configs/train.yaml](configs/train.yaml).

---

## Training (on the laptop GPU)

Details and troubleshooting: [docs/laptop_setup.md](docs/laptop_setup.md) and [notebooks/LEADS_GUIDE.ipynb](notebooks/LEADS_GUIDE.ipynb).

```powershell
# 1. Download the labelled dataset from Roboflow (API key from Roboflow > Settings)
$env:ROBOFLOW_API_KEY = "your-key"
python scripts/download_dataset.py
python scripts/check_dataset.py     # class name, broken labels, image counts vs targets

# 2. Train (settings in configs/train.yaml; imgsz 1280, batch 4 for the GTX 1650's 4 GB — use 2 if out of memory)
yolo detect train cfg=configs/train.yaml

# 3. Measure on the held-out test set (these numbers go in the Targets table)
yolo detect val model=runs/koe_jacket/v1_yolov8n/weights/best.pt data=data/koe-green-jacket-v1/data.yaml split=test

# 4. Install the model for the app
copy runs\koe_jacket\v1_yolov8n\weights\best.pt models\koe_jacket_best.pt

# 5. Offline estimate of PASS/FAIL per student + false PASS rate on the test split
python scripts/evaluate_system.py --save-errors errors
```

Google Colab remains a fallback if the laptop is needed for something else during a long training run. The same `train.yaml` settings apply, with a larger `batch`.

## Running the detector

```powershell
python scripts/check_setup.py      # confirms CUDA GPU, Ultralytics and the webcam
python scripts/run_detector.py     # live PASS/FAIL window; press q to quit
python scripts/run_detector.py --source recording.mp4   # replay a recorded video
python scripts/run_detector.py --source recording.mp4 --save runs/result.mp4 --stride 3   # save the annotated video
python scripts/run_detector.py --imgsz 640   # faster close-up webcam demo, e.g. on a CPU-only laptop
```

Thresholds (jacket confidence, overlap rule, smoothing, alert time) are in [configs/detector.yaml](configs/detector.yaml). A student shown FAIL for `alert_after_seconds` gets a **NO JACKET!** label, and the alert is logged to `logs/alerts_YYYYMMDD.csv` (time, track ID, seconds; no images).

---

## How results are measured

No number goes into a report, the slides or the Targets table unless it comes from one of these:

1. **Detector accuracy**: the `yolo detect val ... split=test` output on the held-out test split (mAP@0.5, precision, recall). Record the dataset version and the model run name with it.
2. **Speed**: the FPS shown by `run_detector.py` on the GTX 1650 in the workshop, with the laptop on mains power.
3. <a id="workshop-trials"></a>**Workshop trial sessions**: a written test plan run in the real workshop with volunteers, in at least one daytime and one fluorescent-only session. For example:
   - Every 2 minutes, compare the app's status for every student in view with the truth (wearing or not) and record correct/incorrect.
   - Include students in teal/green clothing without the jacket, a jacket hung on a chair, students seated, facing away, and at the back of the room.
   - A volunteer takes the jacket off mid-session; time how long until the NO-JACKET alert.

   Record the session on video (with consent) so it can be replayed with `--source` after changing thresholds or models.

---

## Risk Register

| ID | Risk | Likelihood | Impact | Mitigation | Owner |
| :---: | :--- | :---: | :---: | :--- | :---: |
| R1 | Teal / green clothing detected as the jacket (false PASS); teal overlaps the jacket's hue completely | High | High | 100+ hard negatives led by teal/turquoise; keep hue augmentation small; raise `jacket_conf`; add trial failures to Dataset V2 | Lead B, Member 2 |
| R2 | Dataset V1 late (Week 4 freeze), made riskier because capture can't start until the camera position is fixed | High | High | Fix camera position and approval first (M0); weekly image-count check; fallback rule (train on ≥ 250 images) | Lead A, Member 2 |
| R3 | Students hidden by benches, machines or each other | High | Med | Seated/working/occluded photos in the dataset; per-person smoothing; alerts only after 10 s of FAIL | Lead A |
| R4 | Unclear what counts as "wearing" (open jacket, sleeves rolled, tied at waist, under an apron) | Med | Med | Agree the rule with workshop staff before labelling; capture these cases | Leads |
| R5 | Window glare/backlight, fluorescent flicker, colour shift between day and evening | Med | Med | Camera faces away from windows; power-line frequency 50 Hz; capture all 4 lighting sessions | Member 1, Lead A |
| R6 | Students at the back too small to detect | High | High | `imgsz: 1280`; tilt ~30°; check coverage with test frames; add a second camera if needed | Lead A |
| R7 | 4 GB GPU memory limits training at imgsz 1280 | Med | Med | `batch: 4` (2 if out of memory); nano models; Colab fallback | Lead B |
| R8 | Jacket hung on a chair behind a seated student gives a false PASS | Med | Med | Include hung jackets in the dataset; test in trials; tune `min_jacket_overlap` | Leads |
| R9 | Continuous monitoring of a class raises privacy concerns | Med | High | Written approval from the workshop/department; visible notice; the app stores no images by default and logs only times and track IDs | Member 3, Leads |
| R10 | Laptop slows on battery/heat; long USB cable to a high-mounted camera drops out | Med | Med | Mains power, High-performance plan; use an active (powered) USB extension; check FPS during trials | Lead A |
| R11 | Test-set scores look better than real use (near-duplicate frames from a fixed camera) | High | Med | Frames ≥ 15 s apart; one session per split; trust workshop trials over test mAP | Lead B |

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
│   ├── compliance.py            # Jacket-to-person matching + smoothing + NO-JACKET alerts (unit-tested)
│   ├── check_dataset.py         # Validate a downloaded dataset before training
│   ├── evaluate_system.py       # PASS/FAIL accuracy + false PASS rate on the test split
│   ├── profile_color.py         # Measure the jacket's HSV/RGB colour range from photos
│   └── generate_charts.py       # Rebuilds docs/figures/
├── tests/
│   ├── test_compliance.py
│   └── test_alerts_and_dataset.py
├── notebooks/
│   ├── LEADS_GUIDE.ipynb        # Lead A & B: setup, training, evaluation, app, tuning
│   ├── DATASET_TEAM_GUIDE.ipynb # Members 1–3: capture & labelling (beginner friendly)
│   └── PAPERWORK_GUIDE.ipynb    # Member 3 (+ all): proposal, reports, slides, final report
├── docs/
│   ├── laptop_setup.md          # Install, train, run, troubleshoot on the laptop
│   ├── profiling.md             # Environment/lighting & jacket colour/occlusion profile
│   └── figures/                 # Gantt, WBS, pipeline diagrams, jacket reference & colour profile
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
