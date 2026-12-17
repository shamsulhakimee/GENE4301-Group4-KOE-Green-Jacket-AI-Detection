# Handover — KOE Green Jacket Detection System

*Last updated: 17 Dec 2026. Update "Current state" and "Next steps" at the end of each work session.*

**Start with the [README](README.md).** It's the group leader's plan: design, targets, team roles, dataset protocol, training and running. This file only covers what the README doesn't: the working rules, what changed recently, and what to do next.

---

## ⚠️ Rule #1: Claude does NOT run GitHub / remote git commands

If you use Claude Code (or any AI assistant) on this project, **it must never run**:

| Blocked | Why |
|---|---|
| `git clone`, `git pull`, `git fetch` | Can overwrite or merge other people's work without you seeing it first |
| `git push` | Publishes to the shared team repo, and can't easily be undone |
| `git remote ...`, `git submodule ...`, `git ls-remote` | Changes or contacts the remote |
| `gh ...` (GitHub CLI) | Acts on GitHub under your account |

**You (the human) run these yourself**, in your own terminal. Claude may use local read-only git (`git status`, `git diff`, `git log`) and may commit locally **only if you ask**.

This is enforced, not just written down:
- [.claude/settings.json](.claude/settings.json) has deny rules for both the Bash and PowerShell tools.
- [.claude/hooks/block_github.sh](.claude/hooks/block_github.sh) is a backup hook that catches variants like `git -C folder push`. It needs `bash`, which is Git Bash on Windows. If `bash` is missing, the deny rules still apply.
- [CLAUDE.md](CLAUDE.md) repeats the rule. Claude Code reads it automatically every session.

The hook is strict on purpose: it also blocks shell commands that merely *mention* these words, e.g. `echo "git push"`. Don't delete these files to get around a block. Run the command yourself.

---

## Git workflow (set by the group leader)

- **Repo:** `https://github.com/shamsulhakimee/GENE4301-Group4-KOE-Green-Jacket-AI-Detection`. The owner and group leader is **shamsulhakimee**.
- **Work on the `test` branch, never `main`.** The leader merges `test` into `main`.
- **To push you must be a collaborator.** The leader adds you under Settings → Collaborators. The repo is public, but public only means read access; without collaborator access a push fails with a `403` error.

```powershell
git switch test           # fresh clone, first time: git switch -c test --track origin/test
git pull                  # ALWAYS pull first: others push to test too
# ...work, then check:
python -m pytest
git status
git add -A
git commit -m "what you changed"
git push
```

If `git pull` reports a **conflict**, stop and read what the other person changed before resolving anything. It is usually a sign that two people built the same thing.

---

## Current state (17 Dec 2026)

**The leader's design (on `test` since 21 Oct):**
- **Hardware and camera:** a laptop with a GTX 1650 and a whole-workshop CCTV view (imgsz 1280).
- **Detection:** a COCO person detector plus a 1-class jacket detector (`KOE_Green_Jacket`), with a jacket-inside-person rule and a 15-frame majority vote.
- **Data:** a Roboflow download script.
- See the README for the rest.

**Added on 2 Nov (by amiruliman592, built on top of the leader's design):**

| What | File | Status |
|---|---|---|
| NO-JACKET alerts: a student shown FAIL for `alert_after_seconds` (10 s) is labelled **NO JACKET!**. The alert is logged once per FAIL streak to `logs/alerts_YYYYMMDD.csv` (time, track ID, seconds; no images). This implements what `configs/detector.yaml` listed as "planned". | `scripts/compliance.py` (`FailAlerter`), `scripts/run_detector.py` | Tested end-to-end on video |
| Dataset checker: exact class name, broken or polygon labels, missing label files, counts against the `configs/dataset.yaml` targets | `scripts/check_dataset.py` | Unit-tested |
| PASS/FAIL evaluation on the test split: correct status per student and false PASS rate, against the README targets. Saves the mistakes as images. | `scripts/evaluate_system.py` | Written; **not yet run on a real model** |
| Tests for the above | `tests/test_alerts_and_dataset.py` | All 18 tests pass |
| GitHub guard, `CLAUDE.md`, this file | `.claude/`, `CLAUDE.md`, `HANDOVER.md` | Hook verified |

**Added on 17 Dec (by amiruliman592), all in `scripts/run_detector.py`:**

| What | How to use it |
|---|---|
| **Confidence on every box.** Person boxes show e.g. `ID 1 FAIL \| person 91%`; jacket boxes show e.g. `jacket 87%`. The person percentage means "this is a person", **not** "wearing the jacket". | Always on |
| **Save a processed video** with the boxes drawn on it (no sound) | `--source video.mp4 --save runs/result.mp4` |
| **Skip frames** so videos process faster | `--stride 3` processes every 3rd frame (video files only) |
| **Smaller inference size** for close-up webcam demos or CPU-only laptops | `--imgsz 640`. Keep the default 1280 for the whole-workshop view |
| For video files, the NO-JACKET alert timer follows the video's own time, not processing time | Automatic |
| Labels stay on screen when someone is close to the camera or at the right edge | Automatic |

Checked on amiruliman592's CPU-only laptop: the webcam runs with person detection, and saving a video works. Jacket boxes were only tested with a **stand-in model**, so real jacket detection is still untested. Rough speeds there at `--imgsz 640` (not GTX 1650 results, so not for the Targets table): about 10 FPS live with the person model only; a 12-second 720p clip took 37 s with two models and `--stride 3`. Nearly all of that time is the models, not video encoding/decoding.

**Not done yet:**
- **No trained jacket model in the app yet.** A teammate is going to train it. Until `models/koe_jacket_best.pt` exists, the app runs in person-only mode, so everyone shows FAIL, even someone wearing the jacket. That's expected.
- **Not yet tested with the real CCTV camera in the workshop.**
- An earlier parallel version (2-class labels, `koe_detector/` package) was **dropped** in favour of the leader's design. It survives only on the local branch `backup-my-work` on amiruliman592's laptop and is not pushed. **Don't revive it.**

---

## Next steps

**Demo plan (proposed):** use the live camera as the main demo and take screenshots from it. Also record one or two 20-30 second clips as backup, and process them with `--save`. Cover: jacket on, no jacket, two people together, and someone in a different green/teal top. Get consent before recording, and keep clips in `data/` or `runs/` (git-ignored), never on GitHub. Screenshots show that it works; accuracy numbers must come from the README's measurements.

1. **Train the jacket model (when Dataset V1 is in Roboflow):** run `download_dataset.py` → `check_dataset.py` → train → `yolo detect val` → `evaluate_system.py --save-errors errors`. All the commands are in the README's Training section. **Whoever trains it:** share `best.pt` through Drive (models are git-ignored). Everyone else saves it as `models/koe_jacket_best.pt` and runs the app as normal.
2. **Look at `errors/`.** Every mistake there is a hint for Dataset V2 (teal clothing? jackets on chairs? people at the back of the room?).
3. **Run the workshop trial sessions** (README: How results are measured). Time the NO-JACKET alert against its ≤ 15 s target.
4. **For the leader:** `run_detector.py` prints `'half' is deprecated ... Use 'quantize'` on every frame with Ultralytics 8.4. It's harmless, but noisy. Fixed for CPU on 17 Dec (`half` is no longer passed there). The GPU path is unchanged; a possible fix is to drop `half` when it's false, but check that it works on the GTX 1650 first.

---

## Things that will bite you

- **The class name must be exactly `KOE_Green_Jacket`.** `check_dataset.py` refuses anything else.
- **Never train on the test split.** Near-duplicate CCTV frames can make the test scores look too good (README risk R11). Trust the workshop trials.
- **`data/`, `runs/`, `models/`, `logs/` and `errors/` are git-ignored on purpose.** Share data via Roboflow and models via Drive. Logs and error images can identify students.
- **Python on amiruliman592's laptop:** use `C:\Users\User\miniconda3\envs\mv\python.exe`. The plain `py` there has no packages. That environment has the **CPU-only build of PyTorch**, so everything there runs on CPU. Either install CUDA PyTorch (`docs/laptop_setup.md`), or train on the leader's GTX 1650 or in Colab.
