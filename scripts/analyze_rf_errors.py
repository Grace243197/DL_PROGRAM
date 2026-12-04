"""Qualitative error analysis for the RF-Prior baseline (W15).

Loads the frozen W13 RF model, scores the subject-disjoint test split, and
exports:

* ``experiments/w15/rf_errors.csv``: every misclassified test window with its
  predicted probabilities and the interpretable prior values,
* ``experiments/w15/rf_error_summary.json``: counts by (true, predicted) pair
  and by subject,
* ``reports/error_cases/*.png``: contact sheets of the most confident errors
  for the main confusion pairs.

The goal is to turn the W13 "alert recall collapse" into inspectable cases
(occlusion, head-down, label boundary), not to add a new model.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CLASS_NAMES = {0: "alert", 5: "low_vigilant", 10: "drowsy"}
INDEX_TO_LABEL = {0: 0, 1: 5, 2: 10}
LABEL_TO_INDEX = {v: k for k, v in INDEX_TO_LABEL.items()}
KEY_FEATURES = [
    "ear_mean", "ear_min", "mar_mean", "mar_max",
    "pitch_mean", "yaw_mean", "roll_mean",
    "ecr_sampled", "blink_events_sampled", "yawn_events_sampled",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joblib", type=Path,
                        default=ROOT / "results" / "rf_prior_full_20261107T132621Z.joblib")
    parser.add_argument("--manifest", type=Path, default=ROOT / "features" / "windows.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments" / "w15")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "reports" / "error_cases")
    parser.add_argument("--top-k", type=int, default=6)
    return parser.parse_args()


def _contact_sheet(rows: pd.DataFrame, path: Path, title: str) -> None:
    tiles = []
    for _, row in rows.iterrows():
        with np.load(ROOT / row["npz_path"], allow_pickle=False) as data:
            frames = np.asarray(data["frames"])
        strip = np.concatenate([frames[i] for i in (0, 5, 10, 15)], axis=1)
        cv2.putText(
            strip,
            f"{row['true_name']}->{row['pred_name']} p={row['confidence']:.2f} s{row['subject_id']}",
            (4, 154), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1, cv2.LINE_AA,
        )
        tiles.append(strip)
    if not tiles:
        return
    sheet = np.concatenate(tiles, axis=0)
    cv2.putText(sheet, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 255), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(".png", sheet)
    if not ok:
        raise RuntimeError(f"PNG encoding failed for {path}")
    path.write_bytes(buffer.tobytes())


def main() -> int:
    args = _parse_args()
    bundle = joblib.load(args.joblib)
    model = bundle["model"]
    features = list(bundle["features"])

    table = pd.read_csv(args.manifest, dtype={"subject_id": str})
    table["subject_id"] = table["subject_id"].astype(str).str.zfill(2)
    test = table.loc[table["split"].astype(str) == "test"].reset_index(drop=True)
    probabilities = model.predict_proba(test[features])
    classes = np.asarray(model.named_steps["randomforestclassifier"].classes_)
    order = [int(np.flatnonzero(classes == value)[0]) for value in (0, 5, 10)]
    probabilities = probabilities[:, order]
    pred_index = probabilities.argmax(axis=1)
    pred_label = np.asarray([INDEX_TO_LABEL[int(i)] for i in pred_index])
    true_label = test["label"].to_numpy(dtype=int)

    result = test.copy()
    result["true_name"] = [CLASS_NAMES[int(v)] for v in true_label]
    result["pred_name"] = [CLASS_NAMES[int(v)] for v in pred_label]
    result["confidence"] = probabilities.max(axis=1)
    result["p_alert"] = probabilities[:, 0]
    result["p_low"] = probabilities[:, 1]
    result["p_drowsy"] = probabilities[:, 2]
    result["correct"] = pred_label == true_label
    result = result[[
        "subject_id", "video_key", "split", "true_name", "pred_name",
        "confidence", "p_alert", "p_low", "p_drowsy", "correct",
        *KEY_FEATURES, "npz_path",
    ]]

    errors = result.loc[~result["correct"]].sort_values("confidence", ascending=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    errors.to_csv(args.output_dir / "rf_errors.csv", index=False)

    pairs = Counter(f"{t}->{p}" for t, p in zip(errors["true_name"], errors["pred_name"]))
    by_subject = Counter(errors["subject_id"])
    summary = {
        "n_test_windows": int(len(result)),
        "n_correct": int(result["correct"].sum()),
        "n_errors": int(len(errors)),
        "accuracy": float(result["correct"].mean()),
        "errors_by_pair": dict(sorted(pairs.items(), key=lambda kv: -kv[1])),
        "errors_by_subject": dict(sorted(by_subject.items(), key=lambda kv: -kv[1])),
        "top_error_confidence_mean": float(errors["confidence"].head(50).mean()),
        "joblib": str(args.joblib),
    }
    with (args.output_dir / "rf_error_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    for pair, count in pairs.most_common(5):
        subset = errors.loc[
            (errors["true_name"] + "->" + errors["pred_name"]) == pair
        ].head(args.top_k)
        safe = pair.replace("->", "_to_")
        _contact_sheet(subset, args.figure_dir / f"{safe}.png", f"{pair} (n={count})")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"csv: {args.output_dir / 'rf_errors.csv'}")
    print(f"figures: {args.figure_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
