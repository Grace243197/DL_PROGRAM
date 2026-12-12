"""Figure 3: subject-disjoint vs within-subject test Macro-F1.

Claim: every model rises sharply when the same subjects and videos appear in
train and test; the CNN cells saturate near 1.0. The within-subject bars are an
upper bound that quantifies leakage, not deployment performance.

Inputs:
  experiments/main/runs.csv
  experiments/within/runs.csv
  results/rf_prior_full_20261107T132621Z.json
  results/rf_prior_full_within_20261126T071228Z.json

Outputs (default):
  figures/Figure3_within_vs_disjoint.{svg,pdf,png,tiff}
  figures/source_data/Figure3_macro_f1.csv

Example:
  python scripts/plot_figure3_macro_f1.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.report_figure_style import (  # noqa: E402
    PALETTE,
    apply_style,
    save_figure,
    write_source_csv,
)

# Mandatory editable-text settings (also applied by apply_style).
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)

# Final bundle: Figure3_within_vs_disjoint.svg / .pdf / .png / .tiff at 600 dpi.
WIDTH_MM = 160.0
HEIGHT_MM = 85.0
DPI = 600
FORMATS = ("svg", "pdf", "png", "tiff")

MODELS = (
    ("RF-Prior", "rf", "RF-Prior"),
    ("CNN-Frame", "frame", "CNN-Frame"),
    ("CNN-Frame-Prior", "frame_prior", "CNN-Frame-\nPrior"),
    ("CNN-GRU", "gru", "CNN-GRU"),
    ("CNN-GRU-Fusion", "gru_prior", "CNN-GRU-\nFusion"),
)
SEEDS = [42, 43, 44]
MAJORITY_BASELINE = 0.167


def _resolve(path: Path | str) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _rf_seed_values(path: Path) -> list[float]:
    payload = _json(path)
    by_seed = {int(item["seed"]): float(item["test"]["macro_f1"]) for item in payload["seeds"]}
    missing = [seed for seed in SEEDS if seed not in by_seed]
    if missing:
        raise SystemExit(f"{path} is missing seeds {missing}")
    return [by_seed[seed] for seed in SEEDS]


def _cnn_seed_values(path: Path, cell: str) -> list[float]:
    table = pd.read_csv(path)
    subset = table.loc[table["cell"].astype(str) == cell].copy()
    subset = subset.loc[subset["seed"].isin(SEEDS)]
    if subset["seed"].duplicated().any():
        subset = subset.sort_values("timestamp_utc").drop_duplicates("seed", keep="last")
    missing = [seed for seed in SEEDS if seed not in set(subset["seed"])]
    if missing:
        raise SystemExit(f"{path} has no {cell!r} run for seeds {missing}")
    subset = subset.set_index("seed").loc[SEEDS]
    return [float(value) for value in subset["test_macro_f1"]]


def _summary(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=1))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--main-runs",
        type=Path,
        default=ROOT / "experiments" / "main" / "runs.csv",
    )
    parser.add_argument(
        "--within-runs",
        type=Path,
        default=ROOT / "experiments" / "within" / "runs.csv",
    )
    parser.add_argument(
        "--rf-json",
        type=Path,
        default=ROOT / "results" / "rf_prior_full_20261107T132621Z.json",
    )
    parser.add_argument(
        "--rf-within-json",
        type=Path,
        default=ROOT / "results" / "rf_prior_full_within_20261126T071228Z.json",
    )
    parser.add_argument(
        "--output-base",
        type=Path,
        default=ROOT / "figures" / "Figure3_within_vs_disjoint",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
    )
    parser.add_argument("--final-report", action="store_true",
                        help="Label the protocol contrast for the final report, leaving the midterm plot intact.")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.final_report:
        args.output_base = ROOT / "figures" / "w16" / "W16_protocol_gap"
    if args.source_dir is None:
        args.source_dir = args.output_base.parent if args.final_report else ROOT / "figures" / "source_data"
    within_label = "Within-subject (shared people)" if args.final_report else "Within-subject (upper bound)"

    disjoint: list[dict] = []
    within: list[dict] = []

    rf_disjoint = _rf_seed_values(_resolve(args.rf_json))
    rf_within = _rf_seed_values(_resolve(args.rf_within_json))
    disjoint.append({"model": "RF-Prior", "values": rf_disjoint})
    within.append({"model": "RF-Prior", "values": rf_within})

    for display, cell, _ in MODELS[1:]:
        disjoint.append(
            {
                "model": display,
                "values": _cnn_seed_values(_resolve(args.main_runs), cell),
            }
        )
        within.append(
            {
                "model": display,
                "values": _cnn_seed_values(_resolve(args.within_runs), cell),
            }
        )

    disjoint_by_model = {item["model"]: item["values"] for item in disjoint}
    within_by_model = {item["model"]: item["values"] for item in within}

    source_rows = []
    for display, _, _ in MODELS:
        for split_name, values in (
            ("subject_disjoint", disjoint_by_model[display]),
            ("within_subject", within_by_model[display]),
        ):
            mean, sd = _summary(values)
            source_rows.append(
                {
                    "model": display,
                    "split": split_name,
                    "mean_macro_f1": round(mean, 6),
                    "sd_seed": round(sd, 6),
                    "n_seeds": len(values),
                    "seed_values": ";".join(f"{value:.6f}" for value in values),
                }
            )
    source_path = write_source_csv(
        source_rows,
        args.source_dir / "Figure3_macro_f1.csv",
        ["model", "split", "mean_macro_f1", "sd_seed", "n_seeds", "seed_values"],
    )

    apply_style()
    fig, ax = plt.subplots(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
    fig.subplots_adjust(left=0.115, right=0.975, bottom=0.20, top=0.84)

    x = np.arange(len(MODELS))
    bar_width = 0.36
    # Build arrays in model order, not in the display-label order.
    disjoint_means = np.asarray([_summary(disjoint_by_model[display])[0] for display, _, _ in MODELS])
    disjoint_sds = np.asarray([_summary(disjoint_by_model[display])[1] for display, _, _ in MODELS])
    within_means = np.asarray([_summary(within_by_model[display])[0] for display, _, _ in MODELS])
    within_sds = np.asarray([_summary(within_by_model[display])[1] for display, _, _ in MODELS])

    error_kw = {
        "elinewidth": 0.8,
        "capthick": 0.8,
        "capsize": 2.0,
        "ecolor": PALETTE["neutral_dark"],
    }
    ax.bar(
        x - bar_width / 2,
        disjoint_means,
        width=bar_width,
        color=PALETTE["blue_main"],
        edgecolor=PALETTE["neutral_dark"],
        linewidth=0.6,
        yerr=disjoint_sds,
        error_kw=error_kw,
        label="Subject-disjoint (primary)",
        zorder=2,
    )
    ax.bar(
        x + bar_width / 2,
        within_means,
        width=bar_width,
        color=PALETTE["blue_soft"],
        edgecolor=PALETTE["neutral_dark"],
        linewidth=0.6,
        yerr=within_sds,
        error_kw=error_kw,
        label=within_label,
        zorder=2,
    )

    for index in range(len(MODELS)):
        delta = within_means[index] - disjoint_means[index]
        top = max(within_means[index] + within_sds[index], disjoint_means[index] + disjoint_sds[index])
        ax.text(
            x[index],
            top + 0.025,
            f"Δ +{delta:.3f}" if args.final_report else f"Δ +{delta:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color=PALETTE["neutral_dark"],
        )

    ax.axhline(
        MAJORITY_BASELINE,
        color=PALETTE["neutral_mid"],
        linewidth=0.6,
        linestyle=(0, (3, 2)),
        zorder=1,
    )

    ax.set_xticks(x, [label for _, _, label in MODELS])
    ax.set_ylim(0.0, 1.12)
    ax.set_yticks([0, 0.25, 0.50, 0.75, 1.00])
    ax.set_ylabel("Window-level Macro-F1 (test)")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#E8E8E8", linewidth=0.5)
    ax.tick_params(axis="x", length=0, pad=3)

    handles = [
        Patch(
            facecolor=PALETTE["blue_main"],
            edgecolor=PALETTE["neutral_dark"],
            linewidth=0.6,
            label="Subject-disjoint (primary)",
        ),
        Patch(
            facecolor=PALETTE["blue_soft"],
            edgecolor=PALETTE["neutral_dark"],
            linewidth=0.6,
            label=within_label,
        ),
        Line2D(
            [0],
            [0],
            color=PALETTE["neutral_mid"],
            linewidth=0.8,
            linestyle=(0, (3, 2)),
            label=f"Majority class ({MAJORITY_BASELINE:.3f})",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01, 1.0, 0.1),
        ncol=3,
        mode="expand",
        borderaxespad=0.0,
        handlelength=1.2,
        columnspacing=1.0,
    )

    saved = save_figure(fig, _resolve(args.output_base), formats=("pdf", "png") if args.final_report else FORMATS, dpi=DPI)
    print("model means (subject-disjoint -> within):")
    for display, _, _ in MODELS:
        print(
            f"  {display:18s} {_summary(disjoint_by_model[display])[0]:.4f} "
            f"-> {_summary(within_by_model[display])[0]:.4f}"
        )
    for path in saved:
        print(f"wrote {path}")
    print(f"wrote {source_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
