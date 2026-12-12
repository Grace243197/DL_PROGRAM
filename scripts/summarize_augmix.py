"""Compare clean-trained and matched-augmentation models on five conditions.

Both inputs are produced by ``scripts/evaluate_corruption.py``.  For each cell
and corruption condition the script reports

* absolute Macro-F1 under both training regimes,
* the within-model corruption delta (condition − original), and
* the difference in that delta between augmentation and clean training.

The last column is the matched-augmentation test: if the clean-trained gains
come from a corruption-induced shortcut, matching the training distribution to
the test conditions should shrink them.

Example
-------
    python scripts/summarize_augmix.py \
        --augmix experiments/corruption/eval_augmix_uniform5.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd


CLASSES = ("alert", "low_vigilant", "drowsy")
CONDITION_ORDER = (
    "original",
    "low_light",
    "motion_blur",
    "eye_occlusion",
    "mouth_occlusion",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "experiments" / "corruption" / "eval_main_clean_models.csv",
    )
    parser.add_argument("--augmix", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _with_delta(frame: pd.DataFrame) -> pd.DataFrame:
    original = frame.loc[
        frame["condition"] == "original", ["cell", "seed", "macro_f1"]
    ].rename(columns={"macro_f1": "macro_f1_original"})
    merged = frame.merge(original, on=["cell", "seed"], how="left")
    merged["delta_macro_f1"] = merged["macro_f1"] - merged["macro_f1_original"]
    return merged


def _aggregate(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["pred_max"] = frame[["pred_alert", "pred_low_vigilant", "pred_drowsy"]].max(
        axis=1
    )
    grouped = frame.groupby(["cell", "condition"], as_index=False).agg(
        n_seeds=("seed", "nunique"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_sd=("macro_f1", "std"),
        delta_mean=("delta_macro_f1", "mean"),
        delta_sd=("delta_macro_f1", "std"),
        qwk_mean=("qwk", "mean"),
        recall_alert_mean=("recall_alert", "mean"),
        recall_drowsy_mean=("recall_drowsy", "mean"),
        pred_alert_mean=("pred_alert", "mean"),
        pred_max_mean=("pred_max", "mean"),
    )
    return grouped


def _per_class_summary(path: Path) -> pd.DataFrame:
    """Aggregate per-class precision/recall/F1 from a confusion CSV."""
    frame = pd.read_csv(path)
    rows = []
    for (cell, seed, condition), group in frame.groupby(
        ["cell", "seed", "condition"]
    ):
        matrix = (
            group.pivot(index="true_class", columns="pred_class", values="count")
            .reindex(index=CLASSES, columns=CLASSES)
            .fillna(0)
            .to_numpy(dtype=np.float64)
        )
        true_positives = np.diag(matrix)
        predicted = matrix.sum(axis=0)
        support = matrix.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            precision = np.where(predicted > 0, true_positives / predicted, 0.0)
            recall = np.where(support > 0, true_positives / support, 0.0)
            f1 = np.where(
                precision + recall > 0,
                2 * precision * recall / (precision + recall),
                0.0,
            )
        for index, cls in enumerate(CLASSES):
            rows.append(
                {
                    "cell": cell,
                    "seed": seed,
                    "condition": condition,
                    "cls": cls,
                    "precision": precision[index],
                    "recall": recall[index],
                    "f1": f1[index],
                }
            )
    per_class = pd.DataFrame(rows)
    return per_class.groupby(["cell", "condition", "cls"], as_index=False).agg(
        n_seeds=("seed", "nunique"),
        precision_mean=("precision", "mean"),
        precision_sd=("precision", "std"),
        recall_mean=("recall", "mean"),
        recall_sd=("recall", "std"),
        f1_mean=("f1", "mean"),
        f1_sd=("f1", "std"),
    )


def main() -> int:
    args = _parse_args()
    baseline = _aggregate(_with_delta(pd.read_csv(args.baseline)))
    augmix = _aggregate(_with_delta(pd.read_csv(args.augmix)))
    baseline = baseline.rename(
        columns={
            "macro_f1_mean": "macro_f1_clean_trained",
            "macro_f1_sd": "macro_f1_clean_trained_sd",
            "delta_mean": "delta_clean_trained",
            "delta_sd": "delta_clean_trained_sd",
            "qwk_mean": "qwk_clean_trained",
            "recall_alert_mean": "recall_alert_clean_trained",
            "recall_drowsy_mean": "recall_drowsy_clean_trained",
            "pred_alert_mean": "pred_alert_clean_trained",
            "pred_max_mean": "pred_max_clean_trained",
        }
    )
    augmix = augmix.rename(
        columns={
            "macro_f1_mean": "macro_f1_augmix",
            "macro_f1_sd": "macro_f1_augmix_sd",
            "delta_mean": "delta_augmix",
            "delta_sd": "delta_augmix_sd",
            "qwk_mean": "qwk_augmix",
            "recall_alert_mean": "recall_alert_augmix",
            "recall_drowsy_mean": "recall_drowsy_augmix",
            "pred_alert_mean": "pred_alert_augmix",
            "pred_max_mean": "pred_max_augmix",
        }
    )
    comparison = baseline.drop(columns=["n_seeds"]).merge(
        augmix.drop(columns=["n_seeds"]), on=["cell", "condition"], how="inner"
    )
    # Descriptive only: different fitted models. Interpret within-regime deltas first.
    comparison["augmix_minus_clean"] = (
        comparison["macro_f1_augmix"] - comparison["macro_f1_clean_trained"]
    )
    comparison["delta_gap"] = (
        comparison["delta_augmix"] - comparison["delta_clean_trained"]
    )
    condition_order = {
        name: index for index, name in enumerate(CONDITION_ORDER)
    }
    comparison["_order"] = comparison["condition"].map(condition_order)
    comparison = (
        comparison.sort_values(["cell", "_order"])
        .drop(columns="_order")
        .reset_index(drop=True)
    )

    output = args.output or args.augmix.with_name(
        args.augmix.stem + "_vs_clean_trained.csv"
    )
    comparison.to_csv(output, index=False)

    baseline_confusion = args.baseline.with_name(
        args.baseline.stem + "_confusion.csv"
    )
    augmix_confusion = args.augmix.with_name(args.augmix.stem + "_confusion.csv")
    per_class_path = output.with_name(output.stem + "_per_class.csv")
    per_class = None
    if baseline_confusion.exists() and augmix_confusion.exists():
        clean = _per_class_summary(baseline_confusion).rename(
            columns={
                "precision_mean": "precision_clean_trained",
                "recall_mean": "recall_clean_trained",
                "f1_mean": "f1_clean_trained",
                "f1_sd": "f1_clean_trained_sd",
            }
        )
        augmented = _per_class_summary(augmix_confusion).rename(
            columns={
                "precision_mean": "precision_augmix",
                "recall_mean": "recall_augmix",
                "f1_mean": "f1_augmix",
                "f1_sd": "f1_augmix_sd",
            }
        )
        drop = ["n_seeds", "precision_sd", "recall_sd"]
        clean = clean.drop(columns=drop)
        augmented = augmented.drop(columns=drop)
        per_class = clean.merge(augmented, on=["cell", "condition", "cls"])
        per_class["delta_f1"] = per_class["f1_augmix"] - per_class["f1_clean_trained"]
        per_class["delta_precision"] = (
            per_class["precision_augmix"] - per_class["precision_clean_trained"]
        )
        per_class["delta_recall"] = (
            per_class["recall_augmix"] - per_class["recall_clean_trained"]
        )
        per_class["_order"] = per_class["condition"].map(condition_order)
        per_class = (
            per_class.sort_values(["cell", "_order", "cls"])
            .drop(columns="_order")
            .reset_index(drop=True)
        )
        per_class.to_csv(per_class_path, index=False)

    print(f"comparison: {output}")
    print("\nMacro-F1 (mean across seeds):")
    print(
        comparison.pivot(index="cell", columns="condition", values="macro_f1_augmix")
        .reindex(columns=list(condition_order))
        .round(4)
        .to_string()
    )
    print("\nCorruption delta, augmix minus clean training:")
    print(
        comparison.pivot(index="cell", columns="condition", values="delta_gap")
        .reindex(columns=list(condition_order))
        .round(4)
        .to_string()
    )
    print("\nWithin-model corruption delta (augmix):")
    print(
        comparison.pivot(index="cell", columns="condition", values="delta_augmix")
        .reindex(columns=list(condition_order))
        .round(4)
        .to_string()
    )
    if per_class is not None:
        print(f"\nper-class: {per_class_path}")
        print("Per-class F1 delta (augmix - clean), mean across cells:")
        print(
            per_class.groupby(["condition", "cls"])["delta_f1"]
            .mean()
            .unstack()
            .reindex(index=list(CONDITION_ORDER))[list(CLASSES)]
            .round(4)
            .to_string()
        )
    mouth = comparison.loc[comparison["condition"] == "mouth_occlusion"]
    if not mouth.empty:
        print("\nMouth-occlusion prediction shares (collapse check):")
        print(
            mouth[
                [
                    "cell",
                    "pred_max_clean_trained",
                    "pred_alert_clean_trained",
                    "pred_max_augmix",
                    "pred_alert_augmix",
                ]
            ]
            .round(3)
            .to_string(index=False)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
