"""
KOE Green Jacket PPE Detection — project plan figures.
Generates the Gantt chart, WBS and system flowchart into docs/figures/
(used in the README, proposal and slides).

Usage:  python scripts/generate_charts.py
"""

import os

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "figures")
os.makedirs(output_dir, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#cbd5e1'
plt.rcParams['axes.linewidth'] = 1.0

COLORS = {
    'Lead A': '#0f766e',     # Teal   (Project Lead: application & integration)
    'Lead B': '#2563eb',     # Blue   (Co-Lead: model training & evaluation)
    'Leads': '#115e59',      # Dark teal (both leads)
    'Member 1': '#7c3aed',   # Purple (Capture lead)
    'Member 2': '#ea580c',   # Orange (Labelling lead)
    'Member 3': '#0284c7',   # Sky    (Paperwork lead)
    'Members': '#9333ea',    # Violet (Members 1-3 together)
    'All Team': '#475569',   # Slate
}

# Week 1 starts 2026-10-01. (task, owner, start_week, duration_weeks, critical)
TASKS = [
    ("1.1 CCTV camera position & profiling", "Leads", 1.0, 1.5, True),
    ("1.2 Laptop CUDA setup & baseline check", "Lead B", 1.0, 1.0, False),
    ("1.3 Proposal + monitoring approval", "Member 3", 1.0, 2.0, True),
    ("1.4 Capture from CCTV position", "Member 1", 2.0, 3.0, True),
    ("1.5 Hard-negative collection", "Member 2", 2.0, 3.0, False),
    ("1.6 Roboflow labelling", "Members", 2.5, 2.5, True),
    ("1.7 Monitoring app + person tracking", "Lead A", 2.0, 3.0, False),
    ("1.8 Dataset V1 freeze & export", "Member 2", 4.5, 0.5, True),
    ("2.1 Train jacket model V1 (laptop GPU)", "Lead B", 5.0, 1.0, True),
    ("2.2 Test-set evaluation & thresholds", "Lead B", 6.0, 1.0, True),
    ("2.3 Integrate jacket model into app", "Lead A", 6.0, 1.0, True),
    ("2.4 Workshop trial sessions", "All Team", 7.0, 2.0, True),
    ("2.5 Mid-project briefing deck", "Member 3", 7.0, 1.0, False),
    ("3.1 Collect failure cases -> Dataset V2", "Members", 9.0, 2.0, False),
    ("3.2 Retrain model V2", "Lead B", 11.0, 1.0, False),
    ("3.3 No-jacket alerts, logging, full-class tests", "Lead A", 9.0, 4.0, False),
    ("3.4 Final report & slides", "Member 3", 12.0, 3.0, False),
    ("3.5 Final showcase", "All Team", 14.0, 1.0, True),
]

MILESTONES = [
    (3.0, "M0: Camera + approval"),
    (5.0, "M1: Dataset V1"),
    (7.0, "M2: First demo"),
    (9.0, "M3: Trials done"),
    (12.0, "M4: Model V2"),
    (15.0, "M5: Delivery"),
]


def generate_gantt_chart():
    fig, ax = plt.subplots(figsize=(15, 8.5), dpi=200)

    for i, (task, owner, start, dur, crit) in enumerate(TASKS):
        ax.barh(i, dur, left=start, height=0.58, color=COLORS[owner],
                edgecolor='#b91c1c' if crit else '#475569', linewidth=2.0 if crit else 0.8, alpha=0.9, zorder=3)
        if dur >= 1.0:
            ax.text(start + dur / 2, i, owner, ha='center', va='center', color='white',
                    fontweight='bold', fontsize=7.5, zorder=4)
        else:
            ax.text(start - 0.08, i, owner, ha='right', va='center', color='#334155', fontsize=7.5, zorder=4)

    for week, label in MILESTONES:
        ax.axvline(x=week, color='#d97706', linestyle='--', linewidth=1.5, alpha=0.85, zorder=2)
        ax.text(week, -0.9, label, ha='center', va='center', fontsize=8.5, fontweight='bold', color='#b45309',
                bbox=dict(boxstyle="round,pad=0.25", facecolor='white', edgecolor='#fcd34d'), zorder=6)

    ax.axvspan(9.0, 15.2, color='#fef2f2', alpha=0.45, zorder=1)

    ax.set_yticks(np.arange(len(TASKS)))
    ax.set_yticklabels([t[0] for t in TASKS], fontsize=8.5)
    ax.set_ylim(len(TASKS) - 0.5, -1.5)
    ax.set_xlabel('Week (Week 1 starts 1 Oct 2026)', fontsize=10.5, fontweight='bold', labelpad=10)
    ax.set_xlim(0.8, 15.3)
    ax.set_xticks(np.arange(1, 15))
    ax.grid(axis='x', linestyle=':', alpha=0.7, zorder=1)

    legend_patches = [
        mpatches.Patch(color=COLORS['Lead A'], label='Lead A — Project Lead (application & integration)'),
        mpatches.Patch(color=COLORS['Lead B'], label='Lead B — Co-Lead (model training & evaluation)'),
        mpatches.Patch(color=COLORS['Leads'], label='Both leads'),
        mpatches.Patch(color=COLORS['Member 1'], label='Member 1 — Capture lead'),
        mpatches.Patch(color=COLORS['Member 2'], label='Member 2 — Labelling lead'),
        mpatches.Patch(color=COLORS['Member 3'], label='Member 3 — Paperwork lead'),
        mpatches.Patch(color=COLORS['Members'], label='Members 1–3 together'),
        mpatches.Patch(color=COLORS['All Team'], label='Whole team'),
        mpatches.Patch(facecolor='none', edgecolor='#b91c1c', linewidth=2.0, label='Critical path'),
        mpatches.Patch(facecolor='#fef2f2', edgecolor='#fca5a5', label='Busy weeks (exams) — improvement only'),
    ]
    ax.legend(handles=legend_patches, loc='lower left', frameon=True, facecolor='white', framealpha=0.95, fontsize=7.8)

    plt.title('KOE Green Jacket PPE Detection — 14-Week Schedule (Laptop Deployment)',
              fontsize=13, fontweight='bold', pad=15)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'gantt_chart.png'))
    plt.close()
    print("[OK] gantt_chart.png")


def generate_wbs_chart():
    fig, ax = plt.subplots(figsize=(15, 9), dpi=200)
    ax.set_xlim(0, 100)
    ax.set_ylim(10, 100)
    ax.axis('off')

    def draw_box(x, y, w, h, text, role, color):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5",
                                             facecolor=color, edgecolor='#0f172a', linewidth=1.5, zorder=3))
        ax.text(x + w / 2, y + h * 0.62, text, ha='center', va='center', fontsize=8.2,
                fontweight='bold', color='white', zorder=4)
        ax.text(x + w / 2, y + h * 0.26, f"[{role}]", ha='center', va='center', fontsize=7.0,
                color='#e2e8f0', zorder=4)

    def draw_line(x1, y1, x2, y2):
        ax.plot([x1, x2], [y1, y2], color='#64748b', linewidth=1.5, zorder=2)

    draw_box(30, 88, 40, 8, "KOE Green Jacket PPE Detection System", "2 Leads + 3 Members", "#0f172a")

    streams = [
        (4, "1.0 Detection Application", "Lead A", "#0f766e", [
            ("1.1 CCTV video capture loop", "Lead A"),
            ("1.2 Person detection & tracking", "Lead A"),
            ("1.3 PASS/FAIL matching rule", "Lead A"),
            ("1.4 On-screen display", "Lead A"),
            ("1.5 No-jacket alerts & logging", "Lead A"),
        ]),
        (28, "2.0 Dataset", "Members 1–3", "#7c3aed", [
            ("2.1 Capture from CCTV view", "Member 1"),
            ("2.2 Hard-negative collection", "Member 2"),
            ("2.3 Roboflow labelling", "Members 1–3"),
            ("2.4 Label QA spot-checks", "Leads"),
            ("2.5 Dataset V1 / V2 freeze", "Member 2"),
        ]),
        (52, "3.0 Model", "Lead B", "#2563eb", [
            ("3.1 CUDA setup & profiling", "Lead B"),
            ("3.2 Train YOLOv8n (GPU)", "Lead B"),
            ("3.3 YOLO11n comparison", "Lead B"),
            ("3.4 Test-set evaluation", "Lead B"),
            ("3.5 Threshold tuning", "Leads"),
        ]),
        (76, "4.0 Paperwork & Testing", "Member 3 + All", "#0284c7", [
            ("4.1 Project proposal", "Member 3"),
            ("4.2 Bi-weekly reports", "Member 3"),
            ("4.3 Mid-project deck", "Member 3"),
            ("4.4 Workshop trials", "All Team"),
            ("4.5 Final report & slides", "Member 3 + All"),
        ]),
    ]

    for sx, title, role, color, items in streams:
        draw_box(sx, 70, 20, 7, title, role, color)
        draw_line(50, 88, sx + 10, 77)
        spine_x = sx + 1
        draw_line(spine_x, 70, spine_x, 58 - (len(items) - 1) * 9.5 + 2.5)
        for j, (text, irole) in enumerate(items):
            y = 58 - j * 9.5
            draw_box(sx + 3, y, 16, 5, text, irole, color)
            draw_line(spine_x, y + 2.5, sx + 3, y + 2.5)

    plt.title("Work Breakdown Structure (WBS)", fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'wbs_structure.png'))
    plt.close()
    print("[OK] wbs_structure.png")


def generate_flowchart():
    fig, ax = plt.subplots(figsize=(15, 5.5), dpi=200)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis('off')

    def node(x, y, w, h, title, sub, color):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.8",
                                             facecolor=color, edgecolor='#0f172a', linewidth=1.5, zorder=3))
        ax.text(x + w / 2, y + h * 0.66, title, ha='center', va='center', fontsize=8.5,
                fontweight='bold', color='white', zorder=4)
        ax.text(x + w / 2, y + h * 0.28, sub, ha='center', va='center', fontsize=7.2, color='#e2e8f0', zorder=4)

    def arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(edgecolor='#475569', arrowstyle='->', lw=2.2), zorder=5)

    node(2, 15, 13, 9, "CCTV-view webcam", "whole workshop\n1920x1080", "#1e293b")
    node(22, 24, 18, 9, "Person detector", "YOLOv8n (COCO) + ByteTrack\nfinds & tracks people", "#0f766e")
    node(22, 6, 18, 9, "Jacket detector", "YOLOv8n trained on\nKOE_Green_Jacket", "#2563eb")
    node(47, 15, 15, 9, "Match jackets\nto people", "jacket box inside\nperson box?", "#7c3aed")
    node(68, 15, 13, 9, "Smooth per person", "majority vote\nover last 15 frames", "#9333ea")
    node(87, 15, 11, 9, "Display & alert", "PASS / FAIL\nalert if FAIL > 10 s\n(planned)", "#16a34a")

    arrow(15.8, 19.5, 21.2, 28.5)
    arrow(15.8, 19.5, 21.2, 10.5)
    arrow(40.8, 28.5, 46.2, 20.5)
    arrow(40.8, 10.5, 46.2, 18.5)
    arrow(62.8, 19.5, 67.2, 19.5)
    arrow(81.8, 19.5, 86.2, 19.5)

    ax.text(31, 37.5, "Both models run on the laptop's NVIDIA GPU (CUDA)", ha='center', va='center',
            fontsize=9.5, fontweight='bold', color='#0f766e',
            bbox=dict(boxstyle="round,pad=0.4", facecolor='#f0fdf4', edgecolor='#86efac'))

    plt.title("Runtime Pipeline — scripts/run_detector.py", fontsize=13, fontweight='bold', pad=12)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'system_flowchart.png'))
    plt.close()
    print("[OK] system_flowchart.png")


if __name__ == "__main__":
    print(f"Writing figures to: {output_dir}")
    generate_gantt_chart()
    generate_wbs_chart()
    generate_flowchart()
