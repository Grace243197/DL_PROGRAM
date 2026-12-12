"""Prior-group ablation for the RF-Prior baseline (W15).

The 34 window priors are partitioned into interpretable groups.  For each
group we run the frozen RF recipe (same hyper-parameters as
``src/data/rf_baseline.py``) under three conditions:

* ``full``          : all 34 priors,
* ``leave_out_<g>`` : all priors except group ``g``,
* ``only_<g>``      : group ``g`` alone.

The primary read-out is the subject-disjoint test Macro-F1 (3 seeds),
with paired per-seed deltas against ``full``.  No CNN is retrained; this
script re-fits the RF baseline for each condition, so it is safe to run on the frozen
``features/windows.csv`` table.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, recall_score)
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
LABELS = [0, 5, 10]
SPLITS = ("train", "val", "test")

METADATA_COLUMNS = {
    "source_file", "video_key", "subject_id", "split", "label", "class_name",
    "window_index", "start_s", "end_s", "npz_path",
    "within_split", "subject_split", "cache_row", "manifest_row",
}

GROUP_PREFIXES = {
    "eye": ("ear_",),
    "mouth": ("mar_",),
    "head_pose": ("pitch_", "yaw_", "roll_"),
}
GROUP_EXACT = {
    "quality": ("detection_failure_rate",),
    "events": ("ecr_sampled", "blink_events_sampled", "yawn_events_sampled"),
}


def build_groups(features: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    assigned: set[str] = set()
    for name, prefixes in GROUP_PREFIXES.items():
        columns = [f for f in features if f.startswith(prefixes)]
        groups[name] = columns
        assigned.update(columns)
    for name, exact in GROUP_EXACT.items():
        columns = [f for f in features if f in exact]
        groups[name] = columns
        assigned.update(columns)
    missing = sorted(set(features) - assigned)
    if missing:
        raise SystemExit(f"unassigned prior columns: {missing}")
    empty = [name for name, columns in groups.items() if not columns]
    if empty:
        raise SystemExit(f"empty prior groups: {empty}")
    return groups


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "quadratic_weighted_kappa": float(cohen_kappa_score(
            y_true, y_pred, labels=LABELS, weights="quadratic")),
        "per_class_recall": dict(zip(
            map(str, LABELS),
            map(float, recall_score(y_true, y_pred, labels=LABELS,
                                    average=None, zero_division=0)),
        )),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "features" / "windows.csv")
    parser.add_argument("--split-column", default="split")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments" / "ablation")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    table = pd.read_csv(args.manifest, dtype={"subject_id": str})
    table["subject_id"] = table["subject_id"].astype(str).str.zfill(2)
    if table["subject_id"].isna().any() or table[["label", args.split_column]].isna().any().any():
        raise SystemExit("manifest has missing subject/label/split values")

    features = [c for c in table.columns if c not in METADATA_COLUMNS]
    groups = build_groups(features)
    subsets = {name: table.loc[table[args.split_column].astype(str) == name]
               for name in SPLITS}
    if any(subset.empty for subset in subsets.values()):
        raise SystemExit(f"empty split in {args.split_column!r}")

    conditions: list[tuple[str, str, list[str]]] = [("full", "full", features)]
    for group, columns in groups.items():
        keep = [f for f in features if f not in columns]
        conditions.append((f"leave_out_{group}", group, keep))
    for group, columns in groups.items():
        conditions.append((f"only_{group}", group, columns))

    print(f"windows: {len(table)} | features: {len(features)} | groups: "
          + ", ".join(f"{k}={len(v)}" for k, v in groups.items()))
    print(f"split column: {args.split_column} | seeds: {args.seeds}")

    results: list[dict] = []
    importances: list[dict] = []
    for condition, group, columns in conditions:
        per_seed = []
        seed_importances = []
        for seed in args.seeds:
            model = make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                RandomForestClassifier(
                    n_estimators=args.n_estimators,
                    min_samples_leaf=args.min_samples_leaf,
                    class_weight="balanced_subsample",
                    random_state=seed,
                    n_jobs=-1,
                ),
            )
            model.fit(subsets["train"][columns], subsets["train"]["label"])
            item = {"seed": seed}
            for split in ("val", "test"):
                subset = subsets[split]
                item[split] = _metrics(
                    subset["label"].to_numpy(), model.predict(subset[columns])
                )
            per_seed.append(item)
            forest = model.named_steps["randomforestclassifier"]
            seed_importances.append(dict(zip(columns, forest.feature_importances_)))
        row = {
            "condition": condition,
            "group": "" if group == "full" else group,
            "n_features": len(columns),
            "features": columns,
            "seeds": per_seed,
            "val_macro_f1_mean": float(np.mean([x["val"]["macro_f1"] for x in per_seed])),
            "val_macro_f1_std": float(np.std([x["val"]["macro_f1"] for x in per_seed], ddof=1)),
            "test_macro_f1_mean": float(np.mean([x["test"]["macro_f1"] for x in per_seed])),
            "test_macro_f1_std": float(np.std([x["test"]["macro_f1"] for x in per_seed], ddof=1)),
            "test_balanced_accuracy_mean": float(np.mean(
                [x["test"]["balanced_accuracy"] for x in per_seed])),
            "test_qwk_mean": float(np.mean(
                [x["test"]["quadratic_weighted_kappa"] for x in per_seed])),
            "test_per_class_recall_mean": {
                label: float(np.mean([x["test"]["per_class_recall"][label] for x in per_seed]))
                for label in map(str, LABELS)
            },
        }
        results.append(row)
        importances.append({
            "condition": condition,
            "group": group,
            "mean_importance": {
                f: float(np.mean([imp[f] for imp in seed_importances]))
                for f in columns
            },
        })
        print(f"{condition:20s} n={len(columns):2d}  "
              f"val={row['val_macro_f1_mean']:.4f}  "
              f"test={row['test_macro_f1_mean']:.4f} ± {row['test_macro_f1_std']:.4f}  "
              f"BA={row['test_balanced_accuracy_mean']:.4f}  "
              f"QWK={row['test_qwk_mean']:+.4f}")

    full = next(row for row in results if row["condition"] == "full")
    full_by_seed = {item["seed"]: item["test"]["macro_f1"] for item in full["seeds"]}
    for row in results:
        row["delta_test_macro_f1_vs_full"] = [
            {"seed": item["seed"],
             "delta": float(item["test"]["macro_f1"] - full_by_seed[item["seed"]])}
            for item in row["seeds"]
        ]
        row["delta_test_macro_f1_mean"] = float(np.mean(
            [item["delta"] for item in row["delta_test_macro_f1_vs_full"]]))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = args.output_dir / f"prior_groups_{timestamp}.json"
    output = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "manifest": str(args.manifest),
        "split_column": args.split_column,
        "seeds": args.seeds,
        "n_windows": {name: len(subset) for name, subset in subsets.items()},
        "feature_groups": groups,
        "rf": {"n_estimators": args.n_estimators,
               "min_samples_leaf": args.min_samples_leaf,
               "class_weight": "balanced_subsample"},
        "results": results,
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)

    csv_path = args.output_dir / f"prior_groups_{timestamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["condition", "group", "n_features", "val_macro_f1",
                         "val_sd", "test_macro_f1", "test_sd",
                         "test_balanced_accuracy", "test_qwk",
                         "delta_test_macro_f1"])
        for row in results:
            writer.writerow([
                row["condition"], row["group"], row["n_features"],
                f"{row['val_macro_f1_mean']:.6f}", f"{row['val_macro_f1_std']:.6f}",
                f"{row['test_macro_f1_mean']:.6f}", f"{row['test_macro_f1_std']:.6f}",
                f"{row['test_balanced_accuracy_mean']:.6f}",
                f"{row['test_qwk_mean']:.6f}",
                f"{row['delta_test_macro_f1_mean']:+.6f}",
            ])

    importance_path = args.output_dir / f"prior_importance_{timestamp}.csv"
    with importance_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["condition", "feature", "mean_importance"])
        for item in importances:
            for feature, value in sorted(
                item["mean_importance"].items(), key=lambda kv: -kv[1]
            ):
                writer.writerow([item["condition"], feature, f"{value:.6f}"])

    print(f"\njson:       {json_path}")
    print(f"csv:        {csv_path}")
    print(f"importance: {importance_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
