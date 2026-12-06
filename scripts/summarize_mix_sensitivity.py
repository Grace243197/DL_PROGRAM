"""Compare corruption deltas across matched-augmentation mixing ratios.

Each input is a ``comparison.csv`` produced by ``scripts/summarize_augmix.py``
(one per mixing scheme).  The script stacks the per-cell, per-condition deltas
into one table so the five-condition pattern can be checked for sensitivity to
the clean/corrupted mixing ratio.

Example
-------
    python scripts/summarize_mix_sensitivity.py \
        --comparison uniform5=experiments/corruption/augmix_uniform5/comparison.csv \
        --comparison clean50=experiments/corruption/augmix_clean50/comparison.csv \
        --comparison clean75=experiments/corruption/augmix_clean75/comparison.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd


CONDITIONS = (
    "original",
    "low_light",
    "motion_blur",
    "eye_occlusion",
    "mouth_occlusion",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--comparison",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="comparison.csv with a regime label, e.g. clean50=path/to/comparison.csv",
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _load(label_path: str) -> pd.DataFrame:
    if "=" not in label_path:
        raise SystemExit(
            f"expected LABEL=PATH, got {label_path!r}"
        )
    label, path = label_path.split("=", 1)
    frame = pd.read_csv(Path(path))
    required = {"cell", "condition", "delta_augmix", "macro_f1_augmix"}
    missing = required - set(frame.columns)
    if missing:
        raise SystemExit(f"{path} is missing columns: {sorted(missing)}")
    return frame.assign(regime=label)


def main() -> int:
    args = _parse_args()
    frames = [_load(item) for item in args.comparison]
    combined = pd.concat(frames, ignore_index=True)
    order = {name: index for index, name in enumerate(CONDITIONS)}
    combined["_order"] = combined["condition"].map(order)
    combined = (
        combined.sort_values(["regime", "cell", "_order"])
        .drop(columns="_order")
        .reset_index(drop=True)
    )
    columns = [
        "regime",
        "cell",
        "condition",
        "macro_f1_augmix",
        "delta_augmix",
        "delta_clean_trained",
        "delta_gap",
    ]
    long_frame = combined[[column for column in columns if column in combined]]
    output = args.output or (
        ROOT / "experiments" / "corruption" / "mix_sensitivity.csv"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    long_frame.to_csv(output, index=False)

    print(f"sensitivity: {output}")
    print("\nDelta by regime (mean across seeds):")
    print(
        combined.pivot_table(
            index=["cell", "condition"],
            columns="regime",
            values="delta_augmix",
            sort=False,
        )
        .round(4)
        .to_string()
    )
    print("\nAbsolute Macro-F1 by regime:")
    print(
        combined.pivot_table(
            index=["cell", "condition"],
            columns="regime",
            values="macro_f1_augmix",
            sort=False,
        )
        .round(4)
        .to_string()
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
