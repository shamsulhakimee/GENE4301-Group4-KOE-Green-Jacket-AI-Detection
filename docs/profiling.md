# Project Profiling: Environment & Object

**Status:** first profile, 21 Oct 2026. Sections marked **TO MEASURE** must be filled in on site with the deployment camera.
Numbers marked *measured* come from real data. Numbers marked *estimate* or *calculated* are reasoning only and must not be reported as results.

**Scope change:** the camera is a **CCTV-style overhead view of the whole workshop**, not a camera at the entrance.
The system checks that every student *inside* the workshop is wearing the jacket, for the whole session.

---

## 1. Environment & Lighting

### 1.1 Lighting conditions (known)

| Condition | When | Light sources | What it does to the image |
| :--- | :--- | :--- | :--- |
| **Day** | Daytime sessions | Daylight through windows + ceiling fluorescent | Brightness varies across the room: bright near windows, darker away from them. Colour is mixed (daylight is bluish, fluorescent depends on the tube) |
| **Fluorescent only** | Early morning, evening, rain/overcast, blinds closed | Ceiling fluorescent tubes | Even but flatter light; colour depends on the tube type |
| **Window glare / backlight** | Sunny hours, depending on window direction | Direct sun through windows | Students standing in front of a window become dark silhouettes; bright patches on floor and benches |

### 1.2 Lighting effects to control

| Effect | Cause | Mitigation |
| :--- | :--- | :--- |
| **Flicker / rolling bands** | Fluorescent tubes flicker at 100 Hz on Malaysia's 50 Hz mains | Set the webcam's *Power-line frequency* to **50 Hz** (anti-flicker) in the camera settings |
| **Colour shift between day and evening** | Daylight and fluorescent have different colour temperatures | Capture dataset photos in **both** conditions; don't rely on one fixed colour threshold (see 2.3) |
| **Backlit students** | Camera facing a window | Mount the camera **with windows behind or beside it**, never facing them |
| **Auto-exposure "pumping"** | Bright window enters or leaves the frame | Keep windows out of the frame where possible; test whether locked exposure is more stable |
| **Dark corners / machine shadows** | Uneven tube layout, tall machines | Map brightness across the room (1.3) and capture training photos in the darkest zones too |

### 1.3 Lighting profile: TO MEASURE

Use a phone lux-meter app, at bench height, at the points marked on a floor plan. That should include at least the 4 corners, the centre, next to each window and in the darkest machine area.

| Session | Time | Weather | Blinds | Lux min / avg / max | Notes (glare, shadows) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Morning | 08:00–09:00 | | | | |
| Midday | 12:00–13:00 | | | | |
| Afternoon | 16:00–17:00 | | | | |
| Fluorescent only | evening / blinds closed | | | | |

Also record:
- [ ] Fluorescent tube type and colour code from the tube label (e.g. `865` = 6500 K cool daylight, `840` = 4000 K neutral white)
- [ ] Which walls have windows, and which direction they face
- [ ] One photo **from the planned camera position** for each session above, to keep as the lighting reference set

### 1.4 Camera mounting: CCTV view

**Planned position:** high in a corner (or the middle of one short wall), looking down across the whole workshop, with the windows behind or beside the camera.

#### Coverage vs. tilt (*calculated*)
Assumptions: 1080p webcam with ~70° horizontal / ~43° vertical field of view, lens at **2.7 m** height, a standing person's chest at ~1.2 m.

| Tilt below horizontal | Nearest chest visible (at bottom of frame) | Farthest chest visible (at top of frame) | Comment |
| :---: | :---: | :---: | :--- |
| 25° | ~1.4 m from the wall | beyond 20 m | Sees far, but people at the back appear small |
| **30°** | **~1.2 m** | **~10 m** | **Good starting point for a ~10 m deep room** |
| 35° | ~1.0 m | ~6 m | Steeper: more top-of-shoulders, less jacket front |

Avoid tilts much steeper than ~40°. From above, the camera sees mostly heads and shoulders, which makes the jacket and person shape harder to recognise.

#### How big a person's torso appears (*calculated*)
Same 70° camera at 1920×1080, torso ~0.45 m wide. "Model sees" is the width after the frame is shrunk to the model's input size.

| Distance from camera | Torso width in the 1080p frame | Model sees at `imgsz=640` | Model sees at `imgsz=1280` |
| :---: | :---: | :---: | :---: |
| 3 m | ~206 px | ~69 px | ~137 px |
| 5 m | ~123 px | ~41 px | ~82 px |
| 8 m | ~77 px | ~26 px | ~51 px |
| 10 m | ~62 px | ~21 px | ~41 px |
| 12 m | ~51 px | ~17 px | ~34 px |

**What this means:** at `imgsz=640`, people beyond ~8 m become too small to detect reliably (below ~30 px). The plan therefore uses **`imgsz=1280`**, and a second camera if the room is deeper than ~10–12 m.
A wider "CCTV" lens (~100°+) shrinks people further, by about 40%. A ~70–80° webcam is the better choice unless the room is very wide.

#### Mounting profile: TO MEASURE
- [ ] Room length × width × ceiling height (m)
- [ ] Bench / machine layout on a floor plan, with the farthest student working position marked
- [ ] Candidate camera positions (2–3) with a test photo from each, checked against the coverage table above
- [ ] Chosen: height ___ m, tilt ___°, camera model ___, field of view ___°
- [ ] Blind spots (behind tall machines, pillars) and whether a second camera is needed

---

## 2. Object: the KOE Green Jacket

Reference photo: [docs/figures/jacket_reference.jpg](figures/jacket_reference.jpg)

### 2.1 Physical description (from the reference photo)

| Feature | Description | Use for detection |
| :--- | :--- | :--- |
| Colour | Solid **teal green** (blue-leaning, *not* neon/lime "HSE green") | Strong cue, but not unique (see 2.3) |
| Type | Long-sleeved, button-front work jacket (shirt-jacket cut) | Shape cue |
| Collar | Pointed shirt collar | Visible from front and side |
| Chest | **Two chest patch pockets with buttoned flaps** | Strong front-view cue that plain shirts don't have |
| Label | White name tag above the right-hand chest pocket (wearer's left) | Small; useful only up close |
| Cuffs / hem | Button cuffs; buttons at the hem sides | Too small to matter at CCTV distance |
| Reflective strips | **None** | Nothing to profile; no retroreflective glare under lights |
| How it's worn | Often **open at the front**, so the jacket shows as two green panels with a shirt between them | Label the *whole* jacket, open middle included |

### 2.2 Colour profile (*measured* from the reference photo)

Measured with [scripts/profile_color.py](../scripts/profile_color.py) over ~105,000 jacket pixels.

![Jacket colour profile](figures/jacket_color_profile.png)

| Channel | 1st pct | 5th pct | **Median** | 95th pct | 99th pct |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Hue, OpenCV (0–179) | 84 | 87 | **89** | 91 | 92 |
| Hue, degrees (0–359) | 168° | 174° | **178°** | 182° | 184° |
| Saturation (0–255) | 110 | 193 | **249** | 255 | 255 |
| Value / brightness (0–255) | 29 | 37 | **108** | 164 | 192 |
| R (0–255) | 0 | 0 | **2** | 26 | 87 |
| G (0–255) | 28 | 36 | **108** | 163 | 191 |
| B (0–255) | 27 | 34 | **103** | 161 | 189 |

| Region | Brightness (V) | Colour |
| :--- | :---: | :--- |
| Median | 108 | `#026C67` RGB(2, 108, 103) |
| Shadow folds | 26–96 | `#02413F` |
| Mid-tone | 96–120 | `#026B66` |
| Lit / highlight | 120–254 | `#048985` |

**Findings**
- **Hue is very consistent** (174–182° for 90% of pixels) across shadows and highlights. Brightness changes darken or lighten the jacket without changing its hue.
- **Brightness varies a lot** (V 37–164) just from folds and shading. Any rule based on brightness would be fragile.
- **Saturation is clipped** (median 249, red ≈ 0). The phone over-processed the photo. A webcam will show a less saturated, slightly duller teal, so the saturation figures here are an upper bound.

### 2.3 Expected colour under the workshop's lighting (*estimate*)

The measured pixels were re-coloured to imitate different lighting. These are **simulations, not measurements**.

| Condition (simulated) | Hue, OpenCV (5th / median / 95th pct) | Hue, degrees (median) |
| :--- | :---: | :---: |
| Reference, milder camera processing | 86 / 89 / 91 | 178° |
| Warm-white fluorescent (~3000 K) | 73 / 79 / 81 | 158° |
| Cool-white fluorescent / daylight (~6500 K) | 93 / 94 / 96 | 188° |
| Window daylight in shade (bluish) | 96 / 97 / 100 | 194° |
| Dim corner (brightness × 0.45) | 86 / 89 / 91 | 178° |
| Window glare (brightness × 1.8) | 86 / 89 / 91 | 178° |

**Provisional working range** (to be replaced with real measurements, see 2.5):

| | OpenCV units | Common units |
| :--- | :---: | :---: |
| Hue | **70 – 100** | 140° – 200° |
| Saturation | **≥ 80** | ≥ 31% |
| Value | **≥ 25** | ≥ 10% |

**What this means for the project**
1. **Colour alone cannot be the detector.** Typical "green" shirts sit around 100–150°, which is close to the jacket under warm light. **Teal, turquoise and emerald clothing overlaps the jacket completely.** The trained YOLO model must also use shape cues (collar, chest pocket flaps, button front, long sleeves).
2. **The hardest negatives are teal/turquoise clothes, not lime-green ones.** The dataset guide's hard-negative list should put teal, turquoise and emerald tops first.
3. **Hue augmentation:** lighting may shift the hue by about −10 to +8 OpenCV units, while the current `hsv_h: 0.01` setting covers only ±1.8. The real day/fluorescent dataset photos should cover this. `hsv_h` can be widened once the on-site measurements confirm the drift.
4. **Brightness augmentation** (`hsv_v: 0.4`) and photos from dim zones remain important, because brightness is the jacket's most variable property.

### 2.4 Occlusion & appearance profile (CCTV view)

| Case | Likelihood (CCTV) | Effect | Handling |
| :--- | :---: | :--- | :--- |
| Lower body hidden by benches / machines | Very high | None for the jacket (it's upper body), but the person box shrinks | Label jackets as usual; partial person boxes are fine |
| Student seated at a bench | High | Jacket front partly hidden by the bench and arms | Include seated photos in the dataset |
| Student facing away (back view) | High | Back is plain green: no pockets or collar front, only colour and outline | Capture plenty of back views; expect lower confidence here |
| Student bending over a machine | Medium | Only shoulders/back visible | Capture it; the per-person smoothing covers short gaps |
| Students overlapping each other | High in groups | Jacket assigned to the wrong person, or hidden | One box per visible jacket part; matching rule picks the tighter person box |
| Jacket worn open | High | Two green panels with a shirt in between | Label the whole jacket outline |
| Sleeves rolled up / jacket tied at the waist | Medium | Little green on the upper body | **Decide the rule** with workshop staff: does this count as wearing it? |
| Jacket hung on a chair or hook | Medium | Jacket visible, but nobody wearing it | Matching rule ignores jackets outside a person box, but a chair behind a seated student can overlap: **false-PASS risk** to test |
| Apron, lab coat or welding gear over the jacket | Unknown | Jacket hidden | **Check with workshop staff** whether this happens; if so, define the rule |
| Bag straps / backpack | Medium | Partly hides the back/shoulders | Capture it |
| Small and far from the camera | High (back of the room) | Too few pixels (see 1.4) | `imgsz=1280` or a second camera |

### 2.5 Object profile: TO MEASURE

- [ ] Photograph the jacket (worn by a person) **with the deployment camera at the chosen position**, in each lighting session from 1.3: near, middle and far
- [ ] Crop the jacket regions and run:
      `python scripts/profile_color.py data/jacket_crops/*.jpg --figure docs/figures/jacket_color_profile_site.png`
- [ ] Replace sections 2.2 and 2.3 with these site measurements, and update the working hue range
- [ ] Photograph 3–5 real teal/green clothes seen in the workshop and measure them the same way, to see how close they come to the jacket
- [ ] Confirm with workshop staff what counts as "wearing" the jacket (open? sleeves rolled? under an apron?)

---

## 3. Impact on the plan

**Applied on 21 Oct 2026** to the README, notebooks, configs and figures. The alert/logging logic is a planned task for Lead A and is not implemented in `run_detector.py` yet.

| Area | Change needed |
| :--- | :--- |
| Dataset capture | Photos from the **CCTV position**: seated, working, back views, all lighting sessions. No longer walk-ins at a door |
| Hard negatives | Lead with teal, turquoise and emerald clothing |
| Model input size | Likely `imgsz: 1280` (train and run), with batch size reduced to fit the 4 GB GPU |
| Speed target | Monitoring a room doesn't need 20 FPS; **2–5 FPS** is enough, which offsets the larger input size |
| Decision logic | "Person has been FAIL for more than N seconds" alert, instead of a per-frame PASS/FAIL at the door; longer smoothing window |
| Trials | Whole-session tests in the workshop instead of walk-in tests |
| Privacy | Continuous classroom monitoring needs **approval from the workshop / department** and visible notice to students |
