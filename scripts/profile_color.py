"""
Measure the KOE Green Jacket's colour range (HSV / RGB) from photos.

Give it images that show mostly the jacket — a reference photo, or jacket crops
cut from deployment-camera frames (e.g. the labelled boxes). Jacket pixels are
picked automatically: saturated pixels in the green-cyan hue band.

Usage:
    python scripts/profile_color.py docs/figures/jacket_reference.jpg
    python scripts/profile_color.py data/jacket_crops/*.jpg --figure docs/figures/jacket_color_profile.png

Hue is reported both in OpenCV units (0-179) and degrees (0-359).
"""

import argparse
import glob

import cv2
import matplotlib.pyplot as plt
import numpy as np

HUE_BAND = (35, 100)   # OpenCV hue: yellow-green .. cyan-blue — wide on purpose
MIN_SAT, MIN_VAL = 60, 25

# Rough white-balance / brightness changes (BGR gains) to estimate how far the
# hue drifts under the workshop's lighting. Estimates only — replace with real
# measurements from the deployment camera.
LIGHTING = [
    ("milder camera processing (saturation x0.6)", None, 1.0),
    ("warm-white fluorescent (~3000 K)", (0.8, 1.0, 1.2), 1.0),
    ("cool-white fluorescent / daylight (~6500 K)", (1.15, 1.0, 0.9), 1.0),
    ("window daylight in shade (bluish)", (1.25, 1.0, 0.95), 1.0),
    ("dim corner (brightness x0.45)", None, 0.45),
    ("window glare (brightness x1.8)", None, 1.8),
]


def jacket_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = ((h >= HUE_BAND[0]) & (h <= HUE_BAND[1]) & (s > MIN_SAT) & (v > MIN_VAL)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return np.zeros(mask.shape, bool)
    return labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])


def percentiles(values, pcts=(1, 5, 50, 95, 99)):
    return dict(zip(pcts, np.percentile(values, pcts).round().astype(int).tolist()))


def hsv_of(bgr_pixels):
    return cv2.cvtColor(np.clip(bgr_pixels, 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", help="Image files or glob patterns")
    parser.add_argument("--figure", help="Save a profile figure to this path")
    args = parser.parse_args()

    paths = [p for pattern in args.images for p in (glob.glob(pattern) or [pattern])]
    images, masks, pixels = [], [], []
    for path in paths:
        img = cv2.imread(path)
        if img is None:
            print(f"skip (unreadable): {path}")
            continue
        m = jacket_mask(img)
        images.append(img)
        masks.append(m)
        pixels.append(img[m])
        print(f"{path}: {m.sum()} jacket pixels ({m.mean() * 100:.0f}% of image)")
    if not pixels:
        raise SystemExit("No jacket pixels found.")

    bgr = np.concatenate(pixels).astype(np.float32)
    hsv = hsv_of(bgr)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    print("\nMeasured (percentiles 1/5/50/95/99)")
    print(f"  Hue  0-179   {percentiles(h)}")
    print(f"  Hue  degrees {dict((k, x * 2) for k, x in percentiles(h).items())}")
    print(f"  Sat  0-255   {percentiles(s)}")
    print(f"  Val  0-255   {percentiles(v)}")
    for name, ch in (("R", 2), ("G", 1), ("B", 0)):
        print(f"  {name}    0-255   {percentiles(bgr[:, ch])}")
    med = np.median(bgr, axis=0).astype(int)
    print(f"  Median colour  RGB({med[2]}, {med[1]}, {med[0]})  #{med[2]:02x}{med[1]:02x}{med[0]:02x}")

    print("\nShading within the jacket (by brightness third)")
    shade_rows = []
    for lo, hi, name in ((0, 33, "shadow folds"), (33, 66, "mid-tone"), (66, 100, "lit / highlight")):
        a, b = np.percentile(v, [lo, hi])
        sel = (v >= a) & (v <= b)
        m = np.median(bgr[sel], axis=0).astype(int)
        hexcol = f"#{m[2]:02x}{m[1]:02x}{m[0]:02x}"
        shade_rows.append((name, hexcol))
        print(f"  {name:16s} V {int(a):3d}-{int(b):3d}  median H {int(np.median(h[sel]))}  S {int(np.median(s[sel]))}  {hexcol}")

    print("\nSimulated lighting (estimates; percentiles 5/50/95)")
    grey = bgr.mean(axis=1, keepdims=True)
    soft = grey + (bgr - grey) * 0.6
    sim_rows = []
    for name, gains, brightness in LIGHTING:
        px = soft * brightness
        if gains:
            px = px * np.array(gains, np.float32)
        sh = hsv_of(px)
        p = lambda a: np.percentile(a, [5, 50, 95]).astype(int).tolist()
        sim_rows.append((name, p(sh[:, 0])))
        print(f"  {name:45s} H {p(sh[:, 0])}  S {p(sh[:, 1])}  V {p(sh[:, 2])}")

    if args.figure:
        fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), dpi=150)
        axes[0].imshow(cv2.cvtColor(images[0], cv2.COLOR_BGR2RGB))
        axes[0].set_title("Reference photo")
        axes[1].imshow(cv2.cvtColor(np.where(masks[0][..., None], images[0], 255).astype(np.uint8), cv2.COLOR_BGR2RGB))
        axes[1].set_title("Pixels measured as jacket")
        for ax in axes[:2]:
            ax.axis("off")

        deg = h.astype(int) * 2
        bins = np.arange(120, 222, 2)
        axes[2].hist(deg, bins=bins, color="#0f766e")
        for name, (lo, mid, hi) in sim_rows[1:4]:
            axes[2].axvspan(lo * 2, hi * 2, alpha=0.12, color="#d97706")
        axes[2].axvspan(100, 150, alpha=0.10, color="#16a34a")
        axes[2].text(125, axes[2].get_ylim()[1] * 0.92, "typical\n'green' shirts", ha="center", fontsize=8, color="#166534")
        axes[2].set_xlim(100, 220)
        axes[2].set_xlabel("Hue (degrees)")
        axes[2].set_title("Hue: measured (bars), lighting drift (orange)")

        swatches = [("median", f"#{med[2]:02x}{med[1]:02x}{med[0]:02x}")] + shade_rows
        for i, (name, hexcol) in enumerate(swatches):
            axes[3].add_patch(plt.Rectangle((0, len(swatches) - 1 - i), 1, 0.85, color=hexcol))
            axes[3].text(1.1, len(swatches) - 1 - i + 0.42, f"{name}  {hexcol}", va="center", fontsize=9)
        axes[3].set_xlim(0, 3.2)
        axes[3].set_ylim(0, len(swatches))
        axes[3].axis("off")
        axes[3].set_title("Colour swatches")

        plt.suptitle("KOE Green Jacket — colour profile", fontweight="bold")
        plt.tight_layout()
        fig.savefig(args.figure)
        print(f"\nFigure saved: {args.figure}")


if __name__ == "__main__":
    main()
