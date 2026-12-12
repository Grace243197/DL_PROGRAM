"""Fill the RF-Prior row of the W13 main table with video-level and CI metrics.

The frozen RF recipe is re-fit (three seeds) on the subject-disjoint train
split; the saved W13 point estimate is unchanged.  For each seed we report the
video-level Macro-F1 (mean probability and majority vote) and subject-level
bootstrap CIs, so the two em-dashes in Table 2 can be replaced.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, recall_score
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model.metrics import aggregate_videos, bootstrap_subject_ci, video_metrics

METADATA_COLUMNS = {
    "source_file", "video_key", "subject_id", "split", "label", "class_name",
    "window_index", "start_s", "end_s", "npz_path",
    "within_split", "subject_split", "cache_row", "manifest_row",
}
LABEL_TO_INDEX = {0: 0, 5: 1, 10: 2}
CLASS_NAMES = ("alert", "low_vigilant", "drowsy")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "features" / "windows.csv")
    parser.add_argument("--split-column", default="split")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--bootstrap-n", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261105)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    table = pd.read_csv(args.manifest, dtype={"subject_id": str})
    table["subject_id"] = table["subject_id"].astype(str).str.zfill(2)
    features = [c for c in table.columns if c not in METADATA_COLUMNS]
    train = table.loc[table[args.split_column].astype(str) == "train"]
    test = table.loc[table[args.split_column].astype(str) == "test"].reset_index(drop=True)

    y_true_raw = test["label"].to_numpy()
    y_true = np.asarray([LABEL_TO_INDEX[int(v)] for v in y_true_raw], dtype=np.int64)
    subjects = test["subject_id"].astype(str).to_numpy()
    videos = test["video_key"].astype(str).to_numpy()

    per_seed = []
    for seed in args.seeds:
        model = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            RandomForestClassifier(
                n_estimators=300, min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=seed, n_jobs=-1,
            ),
        )
        model.fit(train[features], train["label"])
        probabilities = model.predict_proba(test[features])
        classes = np.asarray(model.named_steps["randomforestclassifier"].classes_)
        # predict_proba columns follow `classes_`; reorder to 0/5/10.
        order = [int(np.flatnonzero(classes == value)[0]) for value in (0, 5, 10)]
        probabilities = probabilities[:, order]
        y_pred = np.argmax(probabilities, axis=1)

        aggregate = aggregate_videos(y_true, y_pred, probabilities, videos, subjects)
        video = video_metrics(aggregate, CLASS_NAMES)
        window_ci = bootstrap_subject_ci(
            y_true, y_pred, subjects, "macro_f1",
            args.bootstrap_n, args.bootstrap_seed,
        )
        video_ci = bootstrap_subject_ci(
            aggregate["y_true"], aggregate["y_pred_mean"], aggregate["subjects"],
            "macro_f1", args.bootstrap_n, args.bootstrap_seed,
        )
        recalls = recall_score(y_true, y_pred, labels=[0, 1, 2],
                               average=None, zero_division=0)
        per_seed.append({
            "seed": seed,
            "window_macro_f1": float(f1_score(
                y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)),
            "window_macro_f1_ci": window_ci,
            "video_macro_f1_mean_prob": video["mean_prob"]["macro_f1"],
            "video_macro_f1_majority": video["majority"]["macro_f1"],
            "video_macro_f1_mean_prob_ci": video_ci,
            "num_videos": video["num_videos"],
            "per_class_recall": dict(zip(CLASS_NAMES, map(float, recalls))),
        })
        print(f"seed {seed}: window F1={per_seed[-1]['window_macro_f1']:.4f} "
              f"video mean-prob={video['mean_prob']['macro_f1']:.4f} "
              f"majority={video['majority']['macro_f1']:.4f} "
              f"CI=[{window_ci['low']:.4f}, {window_ci['high']:.4f}]")

    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split_column": args.split_column,
        "seeds": args.seeds,
        "n_test_windows": int(len(test)),
        "n_test_videos": int(video["num_videos"]),
        "n_test_subjects": int(len(np.unique(subjects))),
        "per_seed": per_seed,
        "mean": {
            "window_macro_f1": float(np.mean([x["window_macro_f1"] for x in per_seed])),
            "video_macro_f1_mean_prob": float(np.mean(
                [x["video_macro_f1_mean_prob"] for x in per_seed])),
            "video_macro_f1_majority": float(np.mean(
                [x["video_macro_f1_majority"] for x in per_seed])),
        },
    }
    output = args.output or (
        ROOT / "results"
        / f"rf_prior_video_ci_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(f"mean: {result['mean']}")
    print(f"json: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
