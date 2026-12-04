"""Aggregate W14 corruption evaluations into a delta table.

Reads ``experiments/w14/corruption_eval.csv`` produced by
``scripts/eval_corruption.py`` and writes a long CSV plus a markdown table:
for every cell and corruption, mean ± seed SD of window Macro-F1 and the paired
delta against the same checkpoint's clean score.  Also reports alert recall,
because the W13 failure mode is concentrated there.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _mean_sd(values: pd.Series) -> str:
    values = values.dropna().to_numpy(dtype=float)
    if len(values) == 0:
        return "—"
    if len(values) == 1:
        return f"{values[0]:.4f}"
    return f"{values.mean():.4f} ± {values.std(ddof=1):.4f}"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=ROOT / "experiments" / "w14" / "corruption_eval.csv")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "experiments" / "w14")
    parser.add_argument("--prefix", default="corruption")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    frame = pd.read_csv(args.input)
    required = {"cell", "seed", "label", "window_macro_f1", "alert_recall"}
    missing = required - set(frame.columns)
    if missing:
        raise SystemExit(f"missing columns: {sorted(missing)}")
    for column in ("seed",):
        frame[column] = frame[column].astype(int)

    clean = frame.loc[frame["label"] == "clean", ["cell", "seed", "window_macro_f1"]]
    clean = clean.rename(columns={"window_macro_f1": "clean_macro_f1"})
    merged = frame.merge(clean, on=["cell", "seed"], how="left", validate="many_to_one")
    merged["delta_macro_f1"] = merged["window_macro_f1"] - merged["clean_macro_f1"]

    rows = []
    conditions = [label for label in merged["label"].drop_duplicates()
                  if label != "clean"]
    for cell, group in merged.groupby("cell", sort=False):
        for label in conditions:
            subset = group.loc[group["label"] == label]
            if subset.empty:
                continue
            rows.append({
                "cell": cell,
                "corruption": label,
                "n_seeds": int(subset["seed"].nunique()),
                "window_macro_f1": _mean_sd(subset["window_macro_f1"]),
                "delta_macro_f1": _mean_sd(subset["delta_macro_f1"]),
                "balanced_accuracy": _mean_sd(subset["window_balanced_accuracy"]),
                "alert_recall": _mean_sd(subset["alert_recall"]),
                "low_vigilant_recall": _mean_sd(subset["low_vigilant_recall"]),
                "drowsy_recall": _mean_sd(subset["drowsy_recall"]),
                "window_macro_f1_mean": float(subset["window_macro_f1"].mean()),
                "delta_macro_f1_mean": float(subset["delta_macro_f1"].mean()),
            })
    summary = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / f"{args.prefix}_summary.csv"
    summary.to_csv(csv_path, index=False)

    lines = [
        "| model | corruption | window Macro-F1 | Δ vs clean | alert recall |",
        "|---|---|---:|---:|---:|",
    ]
    for cell in summary["cell"].drop_duplicates():
        subset = summary.loc[summary["cell"] == cell]
        for _, row in subset.iterrows():
            lines.append(
                f"| {cell} | {row['corruption']} | {row['window_macro_f1']} | "
                f"{row['delta_macro_f1']} | {row['alert_recall']} |"
            )
    md_path = args.output_dir / f"{args.prefix}_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\ncsv: {csv_path}")
    print(f"md:  {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
