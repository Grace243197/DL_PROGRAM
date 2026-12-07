"""Aggregate calibration JSONs into a 3-seed table (W15/W16)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path,
                        default=ROOT / "experiments" / "w16" / "calibration")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "experiments" / "w16" / "calibration" / "calibration_summary.csv")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    rows = []
    for path in sorted(args.input_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        rows.append({
            "cell": data["cell"],
            "seed": data.get("seed"),
            "n": data["n"],
            "accuracy": data["accuracy"],
            "mean_confidence": data["mean_confidence"],
            "ece_10bin": data["ece_10bin"],
            "brier": data["brier"],
            "nll": data["nll"],
        })
    frame = pd.DataFrame(rows)
    out_rows = []
    for cell, group in frame.groupby("cell", sort=False):
        out_rows.append({
            "cell": cell,
            # RF has no seed column; report one fitted model instead of 0.
            "n_seeds": int(group["seed"].nunique()) if group["seed"].notna().any() else 1,
            "accuracy_mean": group["accuracy"].mean(),
            "accuracy_sd": group["accuracy"].std(ddof=1) if len(group) > 1 else 0.0,
            "confidence_mean": group["mean_confidence"].mean(),
            "ece_mean": group["ece_10bin"].mean(),
            "ece_sd": group["ece_10bin"].std(ddof=1) if len(group) > 1 else 0.0,
            "brier_mean": group["brier"].mean(),
            "brier_sd": group["brier"].std(ddof=1) if len(group) > 1 else 0.0,
            "nll_mean": group["nll"].mean(),
            "nll_sd": group["nll"].std(ddof=1) if len(group) > 1 else 0.0,
        })
    summary = pd.DataFrame(out_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)

    lines = ["| model | seeds | accuracy | mean confidence | ECE | Brier | NLL |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for _, row in summary.iterrows():
        acc = f"{row['accuracy_mean']:.3f} ± {row['accuracy_sd']:.3f}"
        ece = f"{row['ece_mean']:.3f} ± {row['ece_sd']:.3f}"
        brier = f"{row['brier_mean']:.3f} ± {row['brier_sd']:.3f}"
        nll = f"{row['nll_mean']:.3f} ± {row['nll_sd']:.3f}"
        lines.append(f"| {row['cell']} | {row['n_seeds']} | {acc} | "
                     f"{row['confidence_mean']:.3f} | {ece} | {brier} | {nll} |")
    md_path = args.output.with_suffix(".md")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"csv: {args.output}")
    print(f"md:  {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
