"""Figure 1: architecture of the FiLM-fusion fatigue classifier.

This is the unified-style replacement for the earlier standalone diagram:
Arial text, 7 pt body, 160 mm width, editable SVG/PDF text, and the same
blue/orange/neutral/green roles used in the report.

Outputs (default):
  figures/Figure1_architecture.{svg,pdf,png,tiff}
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.report_figure_style import PALETTE, apply_style, save_figure  # noqa: E402

# Mandatory editable-text settings (also applied by apply_style).
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)

# Final bundle: Figure1_architecture.svg / .pdf / .png / .tiff at 600 dpi.
WIDTH_MM = 160.0
HEIGHT_MM = 86.0
DPI = 600
FORMATS = ("svg", "pdf", "png", "tiff")

BLUE_F, BLUE_E = "#DCE9F7", PALETTE["blue_main"]
OR_F, OR_E = "#FCE3D0", "#C06A28"
GY_F, GY_E = "#EAEAEA", PALETTE["neutral_dark"]
GR_F, GR_E = "#DCF0E2", "#2F6B45"
WH_F, WH_E = "#FFFFFF", "#333333"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-base",
        type=Path,
        default=ROOT / "figures" / "Figure1_architecture",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    apply_style()

    fig, ax = plt.subplots(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 9.2)
    ax.set_aspect("equal")
    ax.axis("off")

    def box(cx, cy, w, h, text, fc, ec, lw=1.0, ls="-", fs=7.0, weight="normal"):
        ax.add_patch(
            FancyBboxPatch(
                (cx - w / 2, cy - h / 2),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=0.10",
                fc=fc,
                ec=ec,
                lw=lw,
                ls=ls,
                zorder=2,
            )
        )
        ax.text(
            cx,
            cy,
            text,
            ha="center",
            va="center",
            fontsize=fs,
            color="#111111",
            zorder=3,
            weight=weight,
            linespacing=1.35,
        )

    def arrow(pts, color="#333333", lw=1.0, ls="-", ms=8):
        ax.add_patch(
            FancyArrowPatch(
                path=MplPath(pts),
                arrowstyle="-|>",
                mutation_scale=ms,
                lw=lw,
                color=color,
                ls=ls,
                shrinkA=0,
                shrinkB=0,
                zorder=1,
            )
        )

    # Main column
    box(8.2, 8.70, 6.6, 0.70, "UTA-RLDD video  →  5-s window, 16 frames", WH_F, WH_E)
    box(8.2, 7.70, 6.6, 0.70, "MediaPipe Face Mesh (468 landmarks)", GY_F, GY_E)
    arrow([(8.2, 8.35), (8.2, 8.05)])

    ax.plot([8.2, 8.2], [7.35, 6.98], color="#333333", lw=1.0, zorder=1)
    ax.plot([3.5, 12.5], [6.98, 6.98], color="#333333", lw=1.0, zorder=1)
    arrow([(3.5, 6.98), (3.5, 6.81)])
    arrow([(12.5, 6.98), (12.5, 6.81)])

    ax.text(3.5, 7.22, "(a) visual branch", ha="center", va="center",
            fontsize=7.0, color=BLUE_E, style="italic")
    ax.text(12.5, 7.22, "(b) prior branch", ha="center", va="center",
            fontsize=7.0, color=OR_E, style="italic")

    # (a) Visual branch
    box(3.5, 6.45, 5.0, 0.78,
        "Aligned face crops\n16 × 3 × 160 × 160", BLUE_F, BLUE_E)
    box(3.5, 5.40, 5.0, 0.72,
        "MobileNetV3-Small (ImageNet)\n→ 16 frame features, 576-d",
        BLUE_F, BLUE_E)
    box(3.5, 4.35, 5.0, 0.72, "causal GRU  →  h in R^d", BLUE_F, BLUE_E)
    arrow([(3.5, 6.09), (3.5, 5.76)])
    arrow([(3.5, 5.04), (3.5, 4.71)])

    # (b) Prior branch
    box(12.5, 6.45, 5.4, 0.72,
        "Per-frame priors: EAR, MAR, ECR,\nblink, yawn, head pose",
        OR_F, OR_E, fs=6.9)
    box(12.5, 5.42, 5.4, 0.95,
        "Window statistics p in R^k\n(mean/std/min/max/trend)\n"
        "+ landmark-failure rate",
        OR_F, OR_E, fs=6.7)
    box(12.5, 4.35, 5.4, 0.72, "MLP  →  gate g = σ(W_p p)", OR_F, OR_E)
    arrow([(12.5, 6.09), (12.5, 5.90)])
    arrow([(12.5, 4.945), (12.5, 4.71)])

    # Fusion and output
    box(8.2, 2.92, 10.2, 0.80,
        "* FiLM modulation:  MLP([h; p; g × h])",
        GY_F, GY_E, lw=1.4, weight="bold", fs=7.4)
    arrow([(8.2, 2.52), (8.2, 2.12)])
    box(8.2, 1.76, 6.6, 0.70,
        "softmax  →  Alert / Low-Vigilant / Drowsy", GR_F, GR_E)

    # h and g into fusion
    arrow([(3.5, 3.99), (3.5, 3.62), (5.3, 3.62), (5.3, 3.32)])
    ax.text(4.30, 3.79, "h", fontsize=7.2, color=BLUE_E, ha="center", va="center")
    arrow([(12.5, 3.99), (12.5, 3.62), (11.1, 3.62), (11.1, 3.32)])
    ax.text(11.60, 3.80, "g", fontsize=7.2, color=OR_E, ha="center", va="center")

    # p bus into fusion and RF baseline
    arrow([(15.2, 5.42), (15.85, 5.42), (15.85, 2.92), (13.3, 2.92)],
          color=OR_E, lw=1.2)
    ax.text(15.52, 5.56, "p", fontsize=7.2, color=OR_E, ha="center", va="center")

    box(14.80, 0.95, 3.2, 0.86,
        "Random Forest\n(RF-Prior) → 3-class", WH_F, "#777777",
        ls=(0, (4, 2)), fs=6.9)
    ax.plot([15.85], [5.00], marker="o", ms=2.4, color="#777777", zorder=4)
    arrow([(15.85, 5.00), (16.55, 5.00), (16.55, 0.95), (16.40, 0.95)],
          color="#777777", lw=0.9, ls=(0, (4, 2)), ms=7)

    # 2x2 design note
    ax.text(0.30, 1.45, "2 × 2 factorial design",
            fontsize=7.0, weight="bold", color="#111111", ha="left", va="top")
    ax.text(0.30, 1.10,
            "temporal: frame-level (avg-pool) / causal GRU\n"
            "prior: absent / FiLM modulation\n"
            "* = proposed: CNN-GRU-Fusion",
            fontsize=6.4, color="#333333", ha="left", va="top", linespacing=1.45)

    saved = save_figure(
        fig,
        args.output_base,
        formats=FORMATS,
        dpi=DPI,
        pad_inches=0.03,
    )
    for path in saved:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
