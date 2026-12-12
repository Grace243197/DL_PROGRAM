"""Generate W15 publication figures and their source data.

Figures:
1. Leave-one-prior-group-out delta Macro-F1 (RF, subject-disjoint, 3 seeds).
2. FiLM vs concat trade-off under all five W15 conditions.
3. Calibration: ECE and Brier for the four CNN cells and RF.
4. Per-subject error rate, RF (seed 44) vs GRU-prior (seed 42).

All figures are 300 dpi PNG + vector PDF, English labels, colorblind-safe.
"""

from __future__ import annotations

from pathlib import Path

if __package__:
    from .summarize_w15 import error_tables, fusion_tables, prior_tables
else:
    from summarize_w15 import error_tables, fusion_tables, prior_tables

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures" / "w15"
SRC_DIR = ROOT / "figures" / "source_data"

PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#999999",
    "yellow": "#F0E442",
    "sky": "#56B4E9",
}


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


def figure_prior_groups() -> None:
    summary = prior_tables()["priors"]
    frame = summary.loc[summary.condition.str.startswith("leave_out_"),
                        ["condition", "delta", "delta_sd"]].copy()
    frame.columns = ["group", "delta_mean", "delta_sd"]
    frame["group"] = frame.group.str.removeprefix("leave_out_")
    frame = frame.sort_values("delta_mean")
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(SRC_DIR / "FigureW15_1_prior_groups.csv", index=False, lineterminator="\n")

    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    colors = [PALETTE["red"] if v < -0.02 else PALETTE["blue"] for v in frame["delta_mean"]]
    ax.barh(frame["group"].str.replace("_", " ").str.capitalize(), frame["delta_mean"], xerr=frame["delta_sd"],
            color=colors, error_kw={"elinewidth": 0.8, "capsize": 2})
    ax.axvline(0, color="black", linewidth=0.6)
    for y, (value, sd) in enumerate(zip(frame["delta_mean"], frame["delta_sd"])):
        offset = sd + 0.003
        ax.text(value - offset if value < 0 else value + offset, y,
                f"{value:+.3f}", va="center",
                ha="right" if value < 0 else "left", fontsize=7)
    ax.set_xlim(float((frame["delta_mean"] - frame["delta_sd"]).min()) - 0.017, 0.008)
    ax.invert_yaxis()
    ax.set_xlabel("Change in test Macro-F1 after removal (mean ± SD across seeds)")
    ax.set_title("RF performance loss by prior group")
    _save(fig, "FigureW15_1_prior_groups")


def figure_fusion() -> None:
    frame = fusion_tables()["fusion"]
    frame.to_csv(SRC_DIR / "FigureW15_2_fusion.csv", index=False, lineterminator="\n")
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.6), sharey=True)
    for ax, (cell, sub), title in zip(axes, frame.groupby("cell", sort=False),
                                      ["Frame + prior", "GRU + prior"]):
        y = np.arange(len(sub))
        ax.axvline(0, color="#777777", linewidth=0.8)
        for pos, row in enumerate(sub.itertuples()):
            ax.errorbar(row.delta, pos, xerr=row.delta_sd, fmt="o", capsize=3, ms=6,
                        color=PALETTE["blue" if row.delta > 0 else "red"])
        ax.set_yticks(y, ["Clean", "Dark", "Gaussian blur", "Eye mask", "Mouth mask"])
        ax.set_xlim(-.10, .10)
        ax.set_xticks([-.1, -.05, 0, .05, .1])
        ax.set_title(title)
        ax.set_axisbelow(True)
        ax.grid(axis="x", linewidth=.5, color="#DDDDDD")
    axes[0].invert_yaxis()
    fig.supxlabel("Macro-F1 difference, FiLM − concat (mean ± paired seed SD)", y=-.12, fontsize=9)
    _save(fig, "FigureW15_2_fusion")


def figure_calibration() -> None:
    path = ROOT / "experiments" / "w16" / "calibration" / "calibration_summary.csv"
    frame = pd.read_csv(path)
    order = ["rf_prior", "frame", "frame_prior", "gru", "gru_prior"]
    frame["cell"] = pd.Categorical(frame["cell"], order, ordered=True)
    frame = frame.sort_values("cell")
    frame.to_csv(SRC_DIR / "FigureW15_3_calibration.csv", index=False, lineterminator="\n")

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6))
    fig.subplots_adjust(wspace=.38)
    x = np.arange(len(frame))
    axes[0].bar(x, frame["ece_mean"], yerr=frame["ece_sd"], capsize=2,
                color=[PALETTE["green"]] + [PALETTE["red"]] * 4)
    axes[0].set_ylim(0, 0.8)
    axes[0].set_ylabel("ECE (10 bins)")
    axes[0].set_title("Expected calibration error")
    axes[1].bar(x, frame["brier_mean"], yerr=frame["brier_sd"], capsize=2,
                color=[PALETTE["green"]] + [PALETTE["red"]] * 4)
    axes[1].set_ylim(0, 1.6)
    axes[1].set_ylabel("Brier score")
    axes[1].set_title("Brier score")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(["RF", "Frame", "Frame+P", "GRU", "GRU+P"],
                           rotation=20, ha="right", fontsize=8)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.5)
        ax.set_axisbelow(True)
    _save(fig, "FigureW15_3_calibration")


def figure_subject_errors() -> None:
    frame = error_tables()["subjects"]
    subjects = frame["subject_id"]
    rf_rate, cnn_rate = frame.rf_prior_rate, frame.gru_prior_rate
    frame.to_csv(SRC_DIR / "FigureW15_4_subject_errors.csv", index=False, lineterminator="\n")

    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    x = np.arange(len(subjects))
    width = 0.38
    ax.bar(x - width / 2, rf_rate, width, color=PALETTE["green"], label="RF-Prior (seed 44)")
    ax.bar(x + width / 2, cnn_rate, width, color=PALETTE["red"], label="GRU + prior (seed 42)")
    ax.set_xticks(x)
    ax.set_xticklabels(subjects, fontsize=8)
    ax.set_xlabel("Test subject")
    ax.set_ylabel("Error rate")
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, fontsize=8, loc="lower center", ncol=2,
              bbox_to_anchor=(.5, 1.0))
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1))
    _save(fig, "FigureW15_4_subject_errors")


def main() -> int:
    _style()
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    figure_prior_groups()
    figure_fusion()
    figure_calibration()
    figure_subject_errors()
    print(f"figures: {FIG_DIR}")
    print(f"source data: {SRC_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
