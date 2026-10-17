"""Plot validation mAP and the val/train loss ratio for the detector training runs (Fig. 3).

Reads the Ultralytics results.csv of each run (the runs are split between resources/runs,
resources/runs 2 and resources/) and writes resources/training_curves.pdf.
Values are raw per-epoch numbers; nothing is smoothed.
"""

import csv
import glob
import os

import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "training_curves.pdf")

# Highlighted models take the first three categorical slots, which validate on all pairs.
# Line style is a secondary encoding so the figure still reads in greyscale print.
HIGHLIGHT = [
    ("YOLO26n", "20260326_093349", "#2a78d6", "-", 1.8),
    ("YOLOv8n", "20260326_003128", "#eb6834", (0, (4, 1.5)), 1.4),
    # Retrained with AdamW at lr 1e-4; the 2026-08-29 run used optimizer=auto (MuSGD at lr 0.01).
    ("RT-DETR-L", "20261016_adamw", "#1baf7a", (0, (5, 1.5, 1, 1.5)), 1.4),
]
CONTEXT = [
    ("YOLO26s", "20260326_114207"),
    ("YOLOv8s", "20260326_075700"),
    ("YOLO26m", "20260327_204711"),
    ("YOLOv8m", "20260327_153102"),
]
CONTEXT_COLOUR = "#b9b8b3"
TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID = "#e6e5e1"


def find_results(run_id):
    matches = sorted(
        glob.glob(os.path.join(HERE, "runs", f"{run_id}_*", "results.csv"))
        + glob.glob(os.path.join(HERE, "runs 2", f"{run_id}_*", "results.csv"))
        + glob.glob(os.path.join(HERE, f"{run_id}_*", "results.csv"))
    )
    if not matches:
        raise FileNotFoundError(f"no results.csv for run {run_id}")
    return matches[0]


def load(run_id):
    with open(find_results(run_id)) as f:
        rows = list(csv.DictReader(f))
    cols = rows[0].keys()
    train = [c for c in cols if c.startswith("train/") and c.endswith("loss")]
    val = [c for c in cols if c.startswith("val/") and c.endswith("loss")]
    epoch = [int(float(r["epoch"])) for r in rows]
    map50 = [float(r["metrics/mAP50(B)"]) for r in rows]
    map5095 = [float(r["metrics/mAP50-95(B)"]) for r in rows]
    ratio = [sum(float(r[c]) for c in val) / sum(float(r[c]) for c in train) for r in rows]
    # Ultralytics keeps best.pt at the highest fitness, 0.1 * mAP50 + 0.9 * mAP50-95.
    fitness = [0.1 * a + 0.9 * b for a, b in zip(map50, map5095)]
    best = max(range(len(rows)), key=fitness.__getitem__)
    return {"epoch": epoch, "map50": map50, "map5095": map5095, "ratio": ratio, "best": best}


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.edgecolor": TEXT_MUTED,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
    })

    highlight = [(name, load(rid), colour, style, width) for name, rid, colour, style, width in HIGHLIGHT]
    context = [(name, load(rid)) for name, rid in CONTEXT]

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.2), sharex=True)
    panels = [
        ("map50", "Validation mAP50", "(a) mAP at IoU 0.5", "higher is better"),
        ("map5095", "Validation mAP50-95", "(b) mAP at IoU 0.5-0.95", "higher is better"),
        # Below 1 only occurs in the first epochs and is not an improvement, so the target is 1, not 0.
        # Each model's ratio uses its own loss terms (RT-DETR-L: GIoU, class, L1; YOLO26 has no DFL),
        # so it shows each model's trend rather than a common scale.
        ("ratio", "Val / train loss", "(c) Generalisation gap", "closer to 1 is better"),
    ]

    for ax, (key, ylabel, title, direction) in zip(axes, panels):
        for name, d in context:
            ax.plot(d["epoch"], d[key], color=CONTEXT_COLOUR, lw=0.8, zorder=1)
        for name, d, colour, style, width in highlight:
            ax.plot(d["epoch"], d[key], color=colour, ls=style, lw=width, zorder=3, label=name)
            b = d["best"]
            ax.plot(d["epoch"][b], d[key][b], "o", ms=4, color=colour,
                    mec="white", mew=0.8, zorder=4)
        # Ultralytics turns mosaic augmentation off for the last 10 epochs (close_mosaic=10);
        # the caption explains the shading.
        ax.axvspan(60.5, 70.5, color=GRID, alpha=0.6, lw=0, zorder=0)
        ax.set_title(title, fontsize=8, color=TEXT, pad=11)
        ax.text(0.5, 1.015, direction, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=6.5, color=TEXT_MUTED, style="italic")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Epoch")
        ax.set_xlim(0, 72)
        ax.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    axes[2].axhline(1.0, color=TEXT_MUTED, lw=0.6, ls=":", zorder=2)

    # One shared legend, including the grey context runs.
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=CONTEXT_COLOUR, lw=0.8))
    labels.append("YOLO26s/m, YOLOv8s/m")
    handles.append(plt.Line2D([], [], ls="", marker="o", ms=4, color=TEXT_MUTED, mec="white"))
    labels.append("Best epoch (best.pt)")
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 1.02), fontsize=7.5, handlelength=2.2, columnspacing=1.4)

    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=1.2)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {OUT}")
    for name, d, *_ in highlight:
        b = d["best"]
        print(f"{name:10s} best epoch {d['epoch'][b]:>2d}: mAP50 {d['map50'][b]:.3f}  "
              f"mAP50-95 {d['map5095'][b]:.3f}  final ratio {d['ratio'][-1]:.2f}")


if __name__ == "__main__":
    main()
