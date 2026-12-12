"""Generate W16 appendix figures: temperature scaling, efficiency, Grad-CAM.

Outputs PNG + PDF in figures/w16/ and source CSVs in figures/source_data/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures" / "w16"
SRC_DIR = ROOT / "figures" / "source_data"

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
GREY = "#999999"


def _style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.bbox": "tight",
    })


def _save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def temperature_figure() -> None:
    frame = pd.read_csv(ROOT / "experiments" / "w16" / "temperature" / "temperature_summary.csv")
    frame.to_csv(SRC_DIR / "FigureW16_1_temperature.csv", index=False)
    cells = ["frame", "frame_prior", "gru", "gru_prior"]
    before = [frame[frame.cell == c].ece_before.mean() for c in cells]
    after = [frame[frame.cell == c].ece_after.mean() for c in cells]
    before_sd = [frame[frame.cell == c].ece_before.std(ddof=1) for c in cells]
    after_sd = [frame[frame.cell == c].ece_after.std(ddof=1) for c in cells]
    x = np.arange(len(cells))
    width = 0.36
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.bar(x - width / 2, before, width, yerr=before_sd, capsize=2,
           color=RED, label="before")
    ax.bar(x + width / 2, after, width, yerr=after_sd, capsize=2,
           color=GREEN, label="after")
    ax.set_xticks(x)
    ax.set_xticklabels(["Frame", "Frame+P", "GRU", "GRU+P"], rotation=15, ha="right")
    ax.set_ylabel("ECE (10 bins)")
    ax.set_ylim(0, 0.8)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_title("Temperature scaling (val-fitted, test-reported)")
    _save(fig, "FigureW16_1_temperature")


def efficiency_figure() -> None:
    frame = pd.read_csv(ROOT / "experiments" / "w16" / "efficiency" / "efficiency.csv")
    frame.to_csv(SRC_DIR / "FigureW16_2_efficiency.csv", index=False)
    cells = list(frame["cell"])
    params = frame["total_params"].to_numpy() / 1e6
    ms = frame["e2e_ms_per_window"].to_numpy()
    x = np.arange(len(cells))
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.4))
    axes[0].bar(x, params, color=BLUE)
    axes[0].set_ylabel("Parameters (M)")
    axes[0].set_title("Model size")
    axes[1].bar(x, ms, color=ORANGE)
    axes[1].set_ylabel("ms / 5-s window")
    axes[1].set_title("Model-only latency")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(["Frame", "Frame+P", "GRU", "GRU+P"], rotation=15, ha="right")
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.5)
        ax.set_axisbelow(True)
    _save(fig, "FigureW16_2_efficiency")


def occlusion_figure() -> None:
    path = ROOT / "experiments" / "w16" / "occlusion" / "occlusion_sensitivity.csv"
    frame = pd.read_csv(path)
    frame["kind"] = frame["mask"].map(
        lambda name: name if name in {"eye", "mouth"} else "random")
    per_window = (frame.groupby(["npz", "kind"])["delta"].mean()
                  .reset_index())
    per_window.to_csv(SRC_DIR / "FigureW16_4_occlusion.csv", index=False, lineterminator="\n")
    stats = per_window.groupby("kind")["delta"].agg(["mean", "std", "count"])
    order = ["eye", "mouth", "random"]
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    ax.bar(order, [stats.loc[k, "mean"] for k in order],
           yerr=[stats.loc[k, "std"] for k in order], capsize=3,
           color=[RED, ORANGE, GREY])
    for index, kind in enumerate(order):
        values = per_window.loc[per_window["kind"] == kind, "delta"]
        ax.scatter(np.full(len(values), index), values, color="black", s=8, zorder=3)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_ylabel("Original − masked probability")
    ax.set_title("Subject 07 · six windows")
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.5)
    ax.set_axisbelow(True)
    _save(fig, "FigureW16_4_occlusion")


def gradcam_figure() -> None:
    paths = [
        ROOT / "reports" / "gradcam" / "07_07_0_c6c24e267436_w000000.png",
        ROOT / "reports" / "gradcam" / "07_07_5_83e9f513d91d_w000000.png",
        ROOT / "reports" / "gradcam" / "07_07_10_bfa97d028469_w000000.png",
        ROOT / "reports" / "gradcam" / "10_10_0_92a48ace7a45_w000076.png",
    ]
    titles = ["true alert -> low (1.00)", "true low -> low (0.90)",
              "true drowsy -> low (0.64)", "true alert -> low (0.79)"]
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 3.6))
    for ax, path, title in zip(axes.ravel(), paths, titles):
        ax.imshow(mpimg.imread(path))
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    fig.suptitle("Grad-CAM examples from the early GRU-prior run", y=1.02)
    _save(fig, "FigureW16_3_gradcam")


def main() -> int:
    _style()
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    temperature_figure()
    efficiency_figure()
    occlusion_figure()
    gradcam_figure()
    print(f"figures: {FIG_DIR}")
    print(f"source data: {SRC_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
