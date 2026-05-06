"""Generate system architecture flowchart for the README."""

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os

os.makedirs("results", exist_ok=True)

BG     = "#0D1117"
PANEL  = "#161B22"
BORDER = "#30363D"
WHITE  = "#E6EDF3"
GRAY   = "#8B949E"
BLUE   = "#4FC3F7"
GREEN  = "#81C784"
ORANGE = "#FFB74D"
PURPLE = "#CE93D8"
RED    = "#EF9A9A"
TEAL   = "#4DB6AC"

fig, ax = plt.subplots(figsize=(16, 10), facecolor=BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 16)
ax.set_ylim(0, 10)
ax.axis("off")

fig.suptitle("AI Adaptive Traffic Management  |  System Architecture",
             fontsize=16, fontweight="bold", color=WHITE, y=0.97)


# ── helper functions ─────────────────────────────────────────────────────────
def box(ax, x, y, w, h, label, sublabel="", colour=BLUE, text_col=BG, radius=0.35):
    rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle=f"round,pad=0.05,rounding_size={radius}",
                          linewidth=1.5, edgecolor=colour,
                          facecolor=colour, zorder=3)
    ax.add_patch(rect)
    ax.text(x, y + (0.12 if sublabel else 0), label,
            ha="center", va="center", fontsize=10, fontweight="bold",
            color=text_col, zorder=4)
    if sublabel:
        ax.text(x, y - 0.28, sublabel,
                ha="center", va="center", fontsize=7.5,
                color=text_col, alpha=0.85, zorder=4)


def dark_box(ax, x, y, w, h, label, sublabel="", colour=BLUE, radius=0.35):
    rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle=f"round,pad=0.05,rounding_size={radius}",
                          linewidth=1.8, edgecolor=colour,
                          facecolor=PANEL, zorder=3)
    ax.add_patch(rect)
    ax.text(x, y + (0.15 if sublabel else 0), label,
            ha="center", va="center", fontsize=10, fontweight="bold",
            color=colour, zorder=4)
    if sublabel:
        ax.text(x, y - 0.27, sublabel,
                ha="center", va="center", fontsize=7.5,
                color=GRAY, zorder=4)


def arrow(ax, x1, y1, x2, y2, colour=GRAY, label=""):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=colour,
                                lw=1.6, mutation_scale=16),
                zorder=2)
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx + 0.12, my, label, ha="left", va="center",
                fontsize=7.5, color=colour, style="italic", zorder=5)


def dashed_box(ax, x, y, w, h, label, colour=GRAY):
    rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle="round,pad=0.05,rounding_size=0.25",
                          linewidth=1.2, edgecolor=colour,
                          facecolor=BG, linestyle="--", zorder=2)
    ax.add_patch(rect)
    ax.text(x, y, label, ha="center", va="center",
            fontsize=8, color=colour, zorder=3)


# ── MAIN PIPELINE (left to right, top row) ───────────────────────────────────
# Row 1 y=7.5  — detection pipeline
dark_box(ax, 1.4,  7.5, 2.2, 1.1, "Camera / Video",    "webcam or .mp4 file",   ORANGE)
dark_box(ax, 4.2,  7.5, 2.2, 1.1, "YOLOv8 Detector",   "vehicle classes 2,3,5,7", RED)
dark_box(ax, 7.0,  7.5, 2.2, 1.1, "Traffic State",     "sliding window buffer",  BLUE)
dark_box(ax, 9.8,  7.5, 2.2, 1.1, "LSTM Predictor",    "2-layer LSTM + Dropout", PURPLE)
dark_box(ax, 12.6, 7.5, 2.2, 1.1, "Signal Controller", "adaptive green timing",  GREEN)

# Arrows top row
for (x1, x2) in [(2.5, 3.1), (5.3, 5.9), (8.1, 8.7), (10.9, 11.5)]:
    arrow(ax, x1, 7.5, x2, 7.5, GRAY)

# ── ROI annotation ───────────────────────────────────────────────────────────
dashed_box(ax, 4.2, 5.8, 2.0, 0.7, "ROI Selector\nutils/roi_selector.py", ORANGE)
arrow(ax, 4.2, 6.15, 4.2, 6.95, ORANGE)
ax.text(4.45, 6.55, "lane\nbboxes", fontsize=7, color=ORANGE, va="center", style="italic")

# ── BOTTOM ROW — outputs ─────────────────────────────────────────────────────
# Row 2 y=4.5  — simulation display
dark_box(ax, 7.0,  4.3, 2.2, 1.1, "Simulation",         "Pygame intersection UI", TEAL)
dark_box(ax, 9.8,  4.3, 2.2, 1.1, "Detection Overlay",  "cv2 bounding boxes",     ORANGE)
dark_box(ax, 12.6, 4.3, 2.2, 1.1, "Metrics Logger",     "CSV + wait/throughput",  BLUE)

# Signal controller down to each output
arrow(ax, 12.6, 6.95, 12.6, 6.0,  GRAY)
# bend left to simulation
ax.annotate("", xy=(7.0, 4.86), xytext=(12.6, 5.8),
            arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.4,
                            connectionstyle="arc3,rad=0.25", mutation_scale=14), zorder=2)
arrow(ax, 12.6, 5.8, 12.6, 4.86, GRAY)
# detection overlay from YOLOv8
ax.annotate("", xy=(9.8, 4.86), xytext=(4.2, 6.95),
            arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.2,
                            connectionstyle="arc3,rad=-0.2", mutation_scale=12,
                            linestyle="dashed"), zorder=2)

# ── TRAINING PIPELINE (bottom-left) ─────────────────────────────────────────
dark_box(ax, 1.4, 4.3, 2.2, 1.1, "Data Generator",    "synthetic CSV (30d)",   ORANGE)
dark_box(ax, 4.2, 4.3, 2.2, 1.1, "train.py",           "MSE | Adam | EarlyStp",  RED)
dark_box(ax, 4.2, 2.3, 2.2, 1.1, "traffic_lstm.pth",   "saved model weights",    PURPLE)

arrow(ax, 2.5, 4.3, 3.1, 4.3, GRAY)
arrow(ax, 4.2, 3.75, 4.2, 2.85, GRAY, "best val")
# weights loaded by predictor
ax.annotate("", xy=(9.8, 6.95), xytext=(5.3, 2.3),
            arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=1.4,
                            connectionstyle="arc3,rad=-0.3", mutation_scale=14), zorder=2)
ax.text(7.2, 2.8, "load weights", fontsize=7.5, color=PURPLE, style="italic")

# ── FEEDBACK LOOP ────────────────────────────────────────────────────────────
# Simulation -> counts -> LSTM (feedback)
ax.annotate("", xy=(7.0, 6.95), xytext=(7.0, 4.86),
            arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4,
                            linestyle="dashed", mutation_scale=13), zorder=2)
ax.text(7.25, 5.9, "update\ncounts", fontsize=7, color=TEAL,
        va="center", style="italic")

# ── LEGEND ───────────────────────────────────────────────────────────────────
legend_items = [
    (ORANGE, "Input / Video"),
    (RED,    "Detection (YOLOv8)"),
    (BLUE,   "State / Logging"),
    (PURPLE, "LSTM Model"),
    (GREEN,  "Signal Control"),
    (TEAL,   "Simulation / UI"),
]
lx, ly = 0.5, 2.8
ax.text(lx, ly + 0.3, "Legend", fontsize=9, fontweight="bold",
        color=WHITE, va="bottom")
for i, (col, lbl) in enumerate(legend_items):
    ry = ly - i * 0.42
    rect = FancyBboxPatch((lx, ry - 0.14), 0.28, 0.28,
                          boxstyle="round,pad=0.03,rounding_size=0.06",
                          linewidth=1.2, edgecolor=col, facecolor=PANEL, zorder=4)
    ax.add_patch(rect)
    ax.text(lx + 0.38, ry, lbl, fontsize=8, color=GRAY, va="center", zorder=5)

# ── FILE LABELS ──────────────────────────────────────────────────────────────
file_map = [
    (1.4,  7.5, "detector.py"),
    (4.2,  7.5, "detector.py"),
    (7.0,  7.5, "lstm_predictor.py"),
    (9.8,  7.5, "lstm_predictor.py"),
    (12.6, 7.5, "signal_controller.py"),
    (7.0,  4.3, "simulation.py"),
    (12.6, 4.3, "utils/metrics.py"),
    (1.4,  4.3, "data_generator.py"),
    (4.2,  4.3, "train.py"),
]
for fx, fy, fname in file_map:
    ax.text(fx, fy - 0.72, fname, ha="center", va="top",
            fontsize=6.5, color=GRAY, style="italic", zorder=5)

# ── MAIN.PY banner ───────────────────────────────────────────────────────────
rect = FancyBboxPatch((0.15, 3.3), 15.7, 5.35,
                      boxstyle="round,pad=0.05,rounding_size=0.4",
                      linewidth=1.5, edgecolor=BORDER,
                      facecolor="none", linestyle="--", zorder=1)
ax.add_patch(rect)
ax.text(8.0, 8.78, "main.py  (orchestration loop)", ha="center",
        fontsize=8, color=BORDER, style="italic", zorder=2)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("results/architecture_flowchart.png", dpi=150,
            facecolor=BG, bbox_inches="tight")
plt.close()
print("Saved -> results/architecture_flowchart.png")
