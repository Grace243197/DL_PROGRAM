"""Generate W15 publication figures and their source data.

Figures:
1. Leave-one-prior-group-out delta Macro-F1 (RF, subject-disjoint, 3 seeds).
2. FiLM vs concat trade-off under clean / blur / eye occlusion.
3. Calibration: ECE and Brier for the four CNN cells and RF.
4. Per-subject error rate, RF vs GRU-prior (seed 42).

All figures are 300 dpi PNG + vector PDF, English labels, colorblind-safe.
"""

from __future__ import annotations

import json
from pathlib import Path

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
    fig.savefig(FIG_DIR / f"{name}.pdf")
    plt.close(fig)


def figure_prior_groups() -> None:
    path = sorted((ROOT / "experiments" / "ablation").glob("prior_groups_*.json"))[-1]
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for result in data["results"]:
        if not result["condition"].startswith("leave_out_"):
            continue
        deltas = [item["delta"] for item in result["delta_test_macro_f1_vs_full"]]
        rows.append({
            "group": result["condition"].replace("leave_out_", ""),
            "delta_mean": float(np.mean(deltas)),
            "delta_sd": float(np.std(deltas, ddof=1)),
        })
    frame = pd.DataFrame(rows).sort_values("delta_mean")
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(SRC_DIR / "FigureW15_1_prior_groups.csv", index=False)

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    colors = [PALETTE["red"] if v < -0.02 else PALETTE["blue"] for v in frame["delta_mean"]]
    ax.barh(frame["group"], frame["delta_mean"], xerr=frame["delta_sd"],
            color=colors, error_kw={"elinewidth": 0.8, "capsize": 2})
    ax.axvline(0, color="black", linewidth=0.6)
    for y, (value, sd) in enumerate(zip(frame["delta_mean"], frame["delta_sd"])):
        offset = sd + 0.003
        ax.text(value - offset if value < 0 else value + offset, y,
                f"{value:+.3f}", va="center",
                ha="right" if value < 0 else "left", fontsize=7)
    ax.set_xlim(float((frame["delta_mean"] - frame["delta_sd"]).min()) - 0.015, 0.004)
    ax.set_xlabel("Δ Macro-F1 when group is removed")
    ax.set_title("Prior-group contribution (RF, subject-disjoint, 3 seeds)")
    _save(fig, "FigureW15_1_prior_groups")


def _fusion_means() -> pd.DataFrame:
    film = pd.read_csv(ROOT / "experiments" / "w14" / "corruption_eval.csv")
    concat = pd.read_csv(ROOT / "experiments" / "w15" / "concat" / "corruption_eval.csv")
    film["fusion"] = "FiLM"
    concat["fusion"] = "concat"
    frame = pd.concat([film, concat], ignore_index=True)
    frame = frame[frame["cell"].isin(["frame_prior", "gru_prior"])]
    frame = frame[frame["label"].isin(["clean", "blur", "eye_occlusion"])]
    return (frame.groupby(["cell", "fusion", "label"], as_index=False)["window_macro_f1"]
            .agg(["mean", "std"]).reset_index())


def figure_fusion() -> None:
    frame = _fusion_means()
    frame.to_csv(SRC_DIR / "FigureW15_2_fusion.csv", index=False)
    conditions = ["clean", "blur", "eye_occlusion"]
    labels = ["Clean", "Blur", "Eye occlusion"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    width = 0.36
    x = np.arange(len(conditions))
    for ax, cell, title in zip(axes, ["frame_prior", "gru_prior"],
                               ["Frame + prior", "GRU + prior"]):
        for offset, fusion, color in [(-width / 2, "FiLM", PALETTE["blue"]),
                                      (width / 2, "concat", PALETTE["orange"])]:
            subset = frame[(frame["cell"] == cell) & (frame["fusion"] == fusion)]
            values = [subset.loc[subset["label"] == c, "mean"].iloc[0] for c in conditions]
            errors = [subset.loc[subset["label"] == c, "std"].iloc[0] for c in conditions]
            ax.bar(x + offset, values, width, yerr=errors, capsize=2,
                   color=color, label=fusion, error_kw={"elinewidth": 0.8})
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(title)
        ax.set_ylim(0, 0.34)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Window Macro-F1")
    axes[1].legend(frameon=False, fontsize=8)
    _save(fig, "FigureW15_2_fusion")


def figure_calibration() -> None:
    path = ROOT / "experiments" / "w16" / "calibration" / "calibration_summary.csv"
    frame = pd.read_csv(path)
    order = ["rf_prior", "frame", "frame_prior", "gru", "gru_prior"]
    frame["cell"] = pd.Categorical(frame["cell"], order, ordered=True)
    frame = frame.sort_values("cell")
    frame.to_csv(SRC_DIR / "FigureW15_3_calibration.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.4))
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
    test = pd.read_csv(ROOT / "features" / "windows.csv", dtype={"subject_id": str})
    test["subject_id"] = test["subject_id"].astype(str).str.zfill(2)
    counts = test[test["split"] == "test"].groupby("subject_id").size()

    rf = pd.read_csv(ROOT / "experiments" / "w15" / "rf_errors.csv",
                     dtype={"subject_id": str})
    rf["subject_id"] = rf["subject_id"].astype(str).str.zfill(2)
    cnn = pd.read_csv(ROOT / "experiments" / "w15" / "cnn_errors" / "gru_prior_seed42_errors.csv",
                      dtype={"subject_id": str})
    cnn["subject_id"] = cnn["subject_id"].astype(str).str.zfill(2)
    subjects = sorted(counts.index)
    rf_rate = [len(rf[rf["subject_id"] == s]) / counts[s] for s in subjects]
    cnn_rate = [len(cnn[cnn["subject_id"] == s]) / counts[s] for s in subjects]
    frame = pd.DataFrame({"subject_id": subjects, "rf_error_rate": rf_rate,
                          "cnn_gru_prior_error_rate": cnn_rate})
    frame.to_csv(SRC_DIR / "FigureW15_4_subject_errors.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    x = np.arange(len(subjects))
    width = 0.38
    ax.bar(x - width / 2, rf_rate, width, color=PALETTE["green"], label="RF-Prior")
    ax.bar(x + width / 2, cnn_rate, width, color=PALETTE["red"], label="GRU-prior")
    ax.set_xticks(x)
    ax.set_xticklabels(subjects, fontsize=8)
    ax.set_xlabel("Test subject")
    ax.set_ylabel("Error rate")
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_title("CNN errors are higher on every subject; RF varies more")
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
