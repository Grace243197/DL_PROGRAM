"""Summarize the official within-subject 4x3 run log.

Produces one row per cell with seed-level mean / SD for the window-level,
video-level, and subject-bootstrap metrics, plus mean per-class recall.

Example:

    python scripts/summarize_within.py \
      --runs experiments/within/runs.csv \
      --output experiments/within/summary.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


CELLS = ("frame", "frame_prior", "gru", "gru_prior")
CLASSES = ("alert", "low_vigilant", "drowsy")
METRICS = (
    "val_macro_f1",
    "test_macro_f1",
    "test_video_macro_f1_mean_prob",
    "test_video_macro_f1_majority",
    "test_qwk",
    "test_macro_f1_ci_low",
    "test_macro_f1_ci_high",
)


def _mean_sd(values: pd.Series) -> tuple[float, float]:
    values = values.dropna().astype(float)
    if values.empty:
        return float("nan"), float("nan")
    sd = values.std(ddof=1) if len(values) > 1 else 0.0
    return float(values.mean()), float(sd)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("experiments/within/runs.csv"))
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/within/summary.csv")
    )
    args = parser.parse_args()

    table = pd.read_csv(args.runs)
    missing = set(CELLS) - set(table["cell"])
    if missing:
        raise SystemExit(f"run log is missing cells: {sorted(missing)}")

    rows = []
    for cell in CELLS:
        sub = table.loc[table["cell"] == cell]
        recalls = pd.DataFrame(
            [json.loads(value) for value in sub["test_per_class_recall"].dropna()]
        )
        row: dict[str, object] = {
            "cell": cell,
            "n_seeds": int(sub["seed"].nunique()),
            "seeds": " ".join(str(int(seed)) for seed in sorted(sub["seed"].unique())),
            "split_column": " ".join(sorted(set(sub["split_column"].astype(str)))),
            "split_sha256": " ".join(sorted(set(sub["split_sha256"].astype(str)))),
            "train_windows": int(sub["train_windows"].iloc[0]),
            "val_windows": int(sub["val_windows"].iloc[0]),
            "test_windows": int(sub["test_windows"].iloc[0]),
        }
        for metric in METRICS:
            mean, sd = _mean_sd(sub[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_sd"] = sd
        for name in CLASSES:
            if name in recalls.columns:
                mean, sd = _mean_sd(recalls[name])
                row[f"test_recall_{name}_mean"] = mean
                row[f"test_recall_{name}_sd"] = sd
        rows.append(row)

    summary = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False, lineterminator="\n")
    print(summary.round(4).to_string(index=False))
    print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
