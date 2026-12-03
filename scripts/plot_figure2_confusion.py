"""Figure 2: subject-disjoint confusion matrices, RF-Prior vs the best CNN.

Claim: under the subject-disjoint split, RF-Prior's advantage comes from much
higher alert recall; the best CNN collapses the alert class into the other two.

Inputs:
  results/rf_prior_full_20261107T132621Z.json
  experiments/main/runs.csv  (log_path points at the per-run JSON logs)

Outputs (default):
  figures/Figure2_confusion_matrices.{svg,pdf,png,tiff}
  figures/Figure2_confusion_matrices.alignment.json
  figures/Figure2_confusion_matrices.alignment.svg
  figures/source_data/Figure2_confusion_counts.csv
  figures/source_data/Figure2_panel_metrics.csv

Example:
  set NATURE_FIGURE_SCRIPTS=.../nature-figure/scripts
  python scripts/plot_figure2_confusion.py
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.report_figure_style import (  # noqa: E402
    CLASS_NAMES,
    PALETTE,
    add_panel_label,
    apply_style,
    load_alignment_helper,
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

# Final bundle: Figure2_confusion_matrices.svg / .pdf / .png / .tiff at 600 dpi.
WIDTH_MM = 183.0
HEIGHT_MM = 80.0
DPI = 600
FORMATS = ("svg", "pdf", "png", "tiff")

CELL_LABELS = {
    "frame": "CNN-Frame",
    "frame_prior": "CNN-Frame-Prior",
    "gru": "CNN-GRU",
    "gru_prior": "CNN-GRU-Fusion",
}


def _resolve(path: Path | str) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _rf_matrices(path: Path, seeds: list[int]) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    data = _load_json(path)
    by_seed = {int(item["seed"]): item for item in data["seeds"]}
    missing = [seed for seed in seeds if seed not in by_seed]
    if missing:
        raise SystemExit(f"{path} is missing seeds {missing}")
    matrices = []
    f1s = []
    rows = []
    for seed in seeds:
        item = by_seed[seed]
        matrix = np.asarray(item["test"]["confusion_matrix"], dtype=float)
        if matrix.shape != (3, 3):
            raise SystemExit(f"unexpected confusion matrix shape {matrix.shape} for seed {seed}")
        matrices.append(matrix)
        f1s.append(float(item["test"]["macro_f1"]))
        rows.append({"model": "RF-Prior", "seed": seed, "matrix": matrix, "macro_f1": f1s[-1]})
    return np.stack(matrices), np.asarray(f1s), rows


def _cnn_matrices(
    runs_path: Path, cell: str, seeds: list[int]
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    table = pd.read_csv(runs_path)
    subset = table.loc[table["cell"].astype(str) == cell].copy()
    subset = subset.loc[subset["seed"].isin(seeds)]
    if subset["seed"].duplicated().any():
        # Keep the most recent run for each seed.
        subset = subset.sort_values("timestamp_utc").drop_duplicates("seed", keep="last")
    missing = [seed for seed in seeds if seed not in set(subset["seed"])]
    if missing:
        raise SystemExit(f"{runs_path} has no {cell!r} run for seeds {missing}")
    matrices = []
    f1s = []
    rows = []
    for seed in seeds:
        record = subset.loc[subset["seed"] == seed].iloc[0]
        log_path = _resolve(record["log_path"])
        payload = _load_json(log_path)
        matrix = np.asarray(payload["test"]["window"]["confusion_matrix"], dtype=float)
        if matrix.shape != (3, 3):
            raise SystemExit(f"unexpected confusion matrix shape {matrix.shape} in {log_path}")
        matrices.append(matrix)
        f1s.append(float(record["test_macro_f1"]))
        rows.append(
            {
                "model": CELL_LABELS[cell],
                "seed": seed,
                "matrix": matrix,
                "macro_f1": f1s[-1],
            }
        )
    return np.stack(matrices), np.asarray(f1s), rows


def _row_normalize(matrix: np.ndarray) -> np.ndarray:
    totals = matrix.sum(axis=1, keepdims=True)
    return np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals > 0)


def _source_rows(model: str, runs: list[dict], mean_counts: np.ndarray, mean_norm: np.ndarray) -> list[dict]:
    rows: list[dict] = []
    for run in runs:
        norm = _row_normalize(run["matrix"])
        for i, true_name in enumerate(CLASS_NAMES):
            for j, pred_name in enumerate(CLASS_NAMES):
                rows.append(
                    {
                        "model": model,
                        "seed": run["seed"],
                        "true_label": true_name,
                        "pred_label": pred_name,
                        "count": int(run["matrix"][i, j]),
                        "row_proportion": round(float(norm[i, j]), 6),
                    }
                )
    for i, true_name in enumerate(CLASS_NAMES):
        for j, pred_name in enumerate(CLASS_NAMES):
            rows.append(
                {
                    "model": model,
                    "seed": "mean_3seeds",
                    "true_label": true_name,
                    "pred_label": pred_name,
                    "count": round(float(mean_counts[i, j]), 3),
                    "row_proportion": round(float(mean_norm[i, j]), 6),
                }
            )
    return rows


def _draw_panel(ax: plt.Axes, matrix: np.ndarray, title: str) -> plt.AxesImage:
    image = ax.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(3), CLASS_NAMES)
    ax.set_yticks(range(3), CLASS_NAMES)
    ax.set_xlabel("Predicted label")
    ax.set_title(title, pad=5)
    ax.tick_params(length=2.5)
    ax.set_facecolor("white")
    for i in range(3):
        for j in range(3):
            value = float(matrix[i, j])
            color = PALETTE["white"] if value > 0.55 else PALETTE["neutral_dark"]
            ax.text(
                j,
                i,
                f"{value * 100:.0f}",
                ha="center",
                va="center",
                fontsize=7,
                color=color,
            )
    return image


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=Path,
        default=ROOT / "experiments" / "main" / "runs.csv",
        help="subject-disjoint run log with log_path column",
    )
    parser.add_argument(
        "--rf-json",
        type=Path,
        default=ROOT / "results" / "rf_prior_full_20261107T132621Z.json",
    )
    parser.add_argument("--cell", default="gru_prior", choices=sorted(CELL_LABELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument(
        "--output-base",
        type=Path,
        default=ROOT / "figures" / "Figure2_confusion_matrices",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=ROOT / "figures" / "source_data",
    )
    parser.add_argument(
        "--no-alignment-qa",
        action="store_true",
        help="skip the blocking panel-alignment gate (not for delivery)",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    seeds = [int(seed) for seed in args.seeds]
    if len(seeds) != 3:
        raise SystemExit("Figure 2 expects exactly three seeds (42 43 44)")

    rf_stack, rf_f1, rf_runs = _rf_matrices(_resolve(args.rf_json), seeds)
    cnn_stack, cnn_f1, cnn_runs = _cnn_matrices(_resolve(args.runs), args.cell, seeds)

    rf_counts = rf_stack.mean(axis=0)
    cnn_counts = cnn_stack.mean(axis=0)
    rf_norm = _row_normalize(rf_counts)
    cnn_norm = _row_normalize(cnn_counts)

    source_rows = _source_rows("RF-Prior", rf_runs, rf_counts, rf_norm)
    source_rows += _source_rows(CELL_LABELS[args.cell], cnn_runs, cnn_counts, cnn_norm)
    counts_path = write_source_csv(
        source_rows,
        args.source_dir / "Figure2_confusion_counts.csv",
        ["model", "seed", "true_label", "pred_label", "count", "row_proportion"],
    )
    metrics_path = write_source_csv(
        [
            {
                "model": "RF-Prior",
                "n_seeds": len(seeds),
                "macro_f1_mean": round(float(rf_f1.mean()), 6),
                "macro_f1_sd": round(float(rf_f1.std(ddof=1)), 6),
            },
            {
                "model": CELL_LABELS[args.cell],
                "n_seeds": len(seeds),
                "macro_f1_mean": round(float(cnn_f1.mean()), 6),
                "macro_f1_sd": round(float(cnn_f1.std(ddof=1)), 6),
            },
        ],
        args.source_dir / "Figure2_panel_metrics.csv",
        ["model", "n_seeds", "macro_f1_mean", "macro_f1_sd"],
    )

    apply_style()
    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4),
        sharey=True,
    )
    fig.subplots_adjust(left=0.115, right=0.865, bottom=0.20, top=0.80, wspace=0.14)
    cax = fig.add_axes([0.885, 0.20, 0.020, 0.60])

    rf_title = f"RF-Prior  |  Macro-F1 {rf_f1.mean():.3f}"
    cnn_title = f"{CELL_LABELS[args.cell]}  |  Macro-F1 {cnn_f1.mean():.3f}"
    image = _draw_panel(ax_a, rf_norm, rf_title)
    _draw_panel(ax_b, cnn_norm, cnn_title)
    ax_a.set_ylabel("True label")
    ax_b.tick_params(labelleft=False)
    add_panel_label(ax_a, "a")
    add_panel_label(ax_b, "b")

    cbar = fig.colorbar(image, cax=cax, ticks=[0, 0.25, 0.50, 0.75, 1.0])
    cbar.ax.set_yticklabels(["0", "25", "50", "75", "100"])
    cbar.set_label("Row-normalized (%)", labelpad=3)
    cbar.outline.set_linewidth(0.6)

    fig.text(
        0.5,
        0.025,
        "3-seed mean; cell values are row-normalized (%)",
        ha="center",
        va="bottom",
        fontsize=6.5,
        color=PALETTE["neutral_mid"],
    )

    base = _resolve(args.output_base)
    if not args.no_alignment_qa:
        require_matplotlib_panel_alignment = load_alignment_helper()
        require_matplotlib_panel_alignment(
            fig,
            json_out=f"{base}.alignment.json",
            overlay_svg=f"{base}.alignment.svg",
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            strict=True,
            axes=[ax_a, ax_b],
            panel_ids=["a", "b"],
            row_groups=[["a", "b"]],
            exclude_axes=[cax],
            require_panel_labels=True,
        )

    saved = save_figure(
        fig,
        base,
        formats=FORMATS,
        dpi=DPI,
        alignment_options=None,
    )
    print(f"RF-Prior test Macro-F1: {rf_f1.mean():.4f} ± {rf_f1.std(ddof=1):.4f} (n={len(seeds)})")
    print(
        f"{CELL_LABELS[args.cell]} test Macro-F1: "
        f"{cnn_f1.mean():.4f} ± {cnn_f1.std(ddof=1):.4f} (n={len(seeds)})"
    )
    for path in saved:
        print(f"wrote {path}")
    print(f"wrote {counts_path}")
    print(f"wrote {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
