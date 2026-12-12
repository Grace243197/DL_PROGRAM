"""Subject-disjoint external validation on NTHU-DDD frames.

The Kaggle NTHU-DDD mirrors are frame-level (no videos), so this is a
frame-level binary probe: freeze MobileNetV3-Small, fit a linear probe on
training subjects, evaluate alert-vs-drowsy on held-out subjects.  The same
frame-level probe is fitted on UTA-RLDD (one valid frame per window) as the
in-domain control, with low-vigilant mapped to alert and to drowsy.

Outputs:
    experiments/w16/external/nthu_metrics.json
    experiments/w16/external/nthu_predictions.csv
    experiments/w16/external/comparison.csv
    figures/w16/FigureW16_5_external.{pdf,png}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.report_figure_style import PALETTE, apply_style

OUT = ROOT / "experiments" / "w16" / "external"
FIG = ROOT / "figures" / "w16"
SRC = ROOT / "figures" / "source_data"
C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)


def load_nthu(directory: Path) -> tuple[np.ndarray, pd.DataFrame]:
    features = np.load(directory / "features.npy").astype(np.float32)
    index = pd.read_csv(directory / "index.csv", dtype={"subject": str})
    if len(index) != len(features):
        raise SystemExit(f"feature/index mismatch: {len(features)} vs {len(index)}")
    valid_path = directory / "valid.npy"
    if not valid_path.exists():
        raise SystemExit(f"missing {valid_path}; rerun extract_nthu_features.py")
    valid = np.load(valid_path).astype(bool)
    if len(valid) != len(index):
        raise SystemExit(f"valid/index mismatch: {len(valid)} vs {len(index)}")
    if not valid.all():
        dropped = int((~valid).sum())
        print(f"NTHU: dropping {dropped} frames without a detected face")
        features = features[valid]
        index = index.loc[valid].reset_index(drop=True)
    return features, index


def load_uta(cache: Path, manifest: Path) -> tuple[np.ndarray, pd.DataFrame]:
    """One valid frame per window, keeping the official split and label."""
    features = np.load(cache / "features.npy", mmap_mode="r")
    valid = np.load(cache / "valid_mask.npy", mmap_mode="r")
    index = pd.read_csv(cache / "index.csv", dtype={"subject_id": str})
    rows, vectors = [], []
    for row in range(len(index)):
        mask = np.flatnonzero(valid[row])
        if mask.size == 0:
            continue
        vectors.append(np.asarray(features[row, mask[0]], dtype=np.float32))
        rows.append({"row": row, "subject": index.iloc[row]["subject_id"],
                     "split": index.iloc[row]["split"], "label": int(index.iloc[row]["label"])})
    return np.stack(vectors), pd.DataFrame(rows)


def split_subjects(subjects: list[str], seed: int, train_ratio=0.7,
                   val_ratio=0.15) -> dict[str, list[str]]:
    subjects = sorted(subjects)
    rng = np.random.default_rng(seed)
    n = len(subjects)
    if n <= 4:
        return {"loso": subjects}
    n_train = max(1, int(round(train_ratio * n)))
    n_val = max(1, int(round(val_ratio * n))) if n >= 6 else 0
    n_test = n - n_train - n_val
    if n_test < 1:
        n_test = 1
        n_train = n - n_val - 1
    order = list(rng.permutation(subjects))
    return {"train": order[:n_train], "val": order[n_train:n_train + n_val],
            "test": order[n_train + n_val:]}


def fit_probe(x_train, y_train, x_val, y_val, seed: int):
    best = None
    for c in C_GRID:
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(C=c, max_iter=3000,
                                                 class_weight="balanced",
                                                 random_state=seed))
        model.fit(x_train, y_train)
        score = f1_score(y_val, model.predict(x_val), average="macro")
        if best is None or score > best[0]:
            best = (score, c, model)
    return best[1], best[2]


def metrics(y_true, y_pred, y_prob) -> dict:
    result = {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "recall_alert": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "recall_drowsy": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }
    if len(np.unique(y_true)) == 2:
        result["auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        result["auc"] = float("nan")
    result["confusion"] = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    result["predicted_positive_rate"] = float(np.mean(y_pred))
    return result


def bootstrap_subjects(subjects, y_true, y_pred, y_prob, rounds: int, seed: int):
    rng = np.random.default_rng(seed)
    unique = np.asarray(sorted(set(subjects)))
    values = []
    for _ in range(rounds):
        picked = rng.choice(unique, size=len(unique), replace=True)
        mask = np.concatenate([np.flatnonzero(subjects == subject) for subject in picked])
        if len(np.unique(y_true[mask])) < 2:
            continue
        values.append(f1_score(y_true[mask], y_pred[mask], average="macro"))
    if not values:
        return {"low": float("nan"), "high": float("nan"), "rounds": 0}
    return {"low": float(np.percentile(values, 2.5)),
            "high": float(np.percentile(values, 97.5)), "rounds": len(values)}


def evaluate_split(x, frame, train_subjects, test_subjects, seed: int,
                   val_subjects=None) -> tuple[dict, pd.DataFrame]:
    train = frame["subject"].isin(train_subjects).to_numpy()
    test = frame["subject"].isin(test_subjects).to_numpy()
    if val_subjects:
        val = frame["subject"].isin(val_subjects).to_numpy()
    else:
        val = train
    c, model = fit_probe(x[train], frame.loc[train, "label"].to_numpy(),
                         x[val], frame.loc[val, "label"].to_numpy(), seed)
    pred = model.predict(x[test])
    prob = model.predict_proba(x[test])[:, 1]
    result = metrics(frame.loc[test, "label"].to_numpy(), pred, prob)
    result["C"] = float(c)
    result["train_frames"] = int(train.sum())
    result["test_frames"] = int(test.sum())
    result["train_subjects"] = sorted(train_subjects)
    result["test_subjects"] = sorted(test_subjects)
    predictions = frame.loc[test, ["subject", "label"]].copy()
    predictions["pred"] = pred
    predictions["prob_drowsy"] = prob
    return result, predictions


def fit_probe_inner_loso(x_train, y_train, subjects_train, seed: int):
    """Pick C by leave-one-subject-out inside the training subjects."""
    best = None
    for c in C_GRID:
        scores = []
        for subject in sorted(set(subjects_train)):
            fit = subjects_train != subject
            hold = ~fit
            if len(np.unique(y_train[fit])) < 2 or len(np.unique(y_train[hold])) < 2:
                continue
            model = make_pipeline(StandardScaler(),
                                  LogisticRegression(C=c, max_iter=3000,
                                                     class_weight="balanced",
                                                     random_state=seed))
            model.fit(x_train[fit], y_train[fit])
            scores.append(f1_score(y_train[hold], model.predict(x_train[hold]),
                                   average="macro"))
        if not scores:
            continue
        score = float(np.mean(scores))
        if best is None or score > best[0]:
            best = (score, c)
    chosen = 1.0 if best is None else best[1]
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(C=chosen, max_iter=3000,
                                             class_weight="balanced",
                                             random_state=seed))
    model.fit(x_train, y_train)
    return chosen, model


def evaluate_loso(x, frame, seed: int):
    results = []
    predictions = []
    for subject in sorted(frame["subject"].unique()):
        train = frame["subject"] != subject
        test = frame["subject"] == subject
        c, model = fit_probe_inner_loso(
            x[train], frame.loc[train, "label"].to_numpy(),
            frame.loc[train, "subject"].to_numpy(), seed)
        pred = model.predict(x[test])
        prob = model.predict_proba(x[test])[:, 1]
        row = metrics(frame.loc[test, "label"].to_numpy(), pred, prob)
        row["C"] = float(c)
        row["test_subject"] = subject
        row["test_frames"] = int(test.sum())
        results.append(row)
        part = frame.loc[test, ["subject", "label"]].copy()
        part["pred"] = pred
        part["prob_drowsy"] = prob
        predictions.append(part)
    return results, pd.concat(predictions, ignore_index=True)


def utha_control(x, frame, cache, manifest):
    rows = []
    for name, mapping in {"low_as_alert": {0: 0, 5: 0, 10: 1},
                          "low_as_drowsy": {0: 0, 5: 1, 10: 1}}.items():
        binary = frame.copy()
        binary["label"] = binary["label"].map(mapping)
        train = binary["split"] == "train"
        val = binary["split"] == "val"
        test = binary["split"] == "test"
        c, model = fit_probe(x[train], binary.loc[train, "label"].to_numpy(),
                             x[val], binary.loc[val, "label"].to_numpy(), 42)
        pred = model.predict(x[test])
        prob = model.predict_proba(x[test])[:, 1]
        row = metrics(binary.loc[test, "label"].to_numpy(), pred, prob)
        row.update({"dataset": "UTA-RLDD", "mapping": name, "C": float(c),
                    "train_frames": int(train.sum()), "test_frames": int(test.sum())})
        rows.append(row)
    return rows


def make_figure(nthu: dict, utha_rows: list[dict], path_stem: str) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.1, 1.0]})
    ax = axes[0]
    names = ["NTHU-DDD\n(external, frame)", "UTA low→alert", "UTA low→drowsy"]
    values = [nthu["macro_f1"]] + [row["macro_f1"] for row in utha_rows]
    lows = [nthu["macro_f1_ci"]["low"]] + [row["macro_f1"] for row in utha_rows]
    highs = [nthu["macro_f1_ci"]["high"]] + [row["macro_f1"] for row in utha_rows]
    colors = [PALETTE["blue_main"], PALETTE["blue_soft"], PALETTE["neutral_mid"]]
    ax.bar(names, values, color=colors, width=0.55)
    ax.errorbar(range(len(values)), values,
                yerr=[np.array(values) - np.array(lows), np.array(highs) - np.array(values)],
                fmt="none", ecolor=PALETTE["neutral_dark"], capsize=3, linewidth=0.8)
    for index, value in enumerate(values):
        ax.text(index, value + 0.015, f"{value:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Macro-F1 (binary)")
    ax.set_title("Subject-disjoint binary probe")
    ax.tick_params(axis="x", labelsize=6.5)

    ax = axes[1]
    labels = ["NTHU-DDD", "UTA low→alert", "UTA low→drowsy"]
    auc = [nthu.get("auc", np.nan)] + [row.get("auc", np.nan) for row in utha_rows]
    ax.bar(labels, auc, color=colors, width=0.55)
    for index, value in enumerate(auc):
        if np.isfinite(value):
            ax.text(index, value + 0.015, f"{value:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Ranking quality")
    ax.tick_params(axis="x", labelsize=6.5)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(FIG / f"{path_stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nthu-dir", type=Path, default=ROOT / "features" / "nthu_ddd")
    parser.add_argument("--uta-cache", type=Path,
                        default=ROOT / "features" / "mobilenet_v3_small_16x576")
    parser.add_argument("--manifest", type=Path, default=ROOT / "features" / "windows.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    SRC.mkdir(parents=True, exist_ok=True)

    x_nthu, frame_nthu = load_nthu(args.nthu_dir)
    subjects = sorted(frame_nthu["subject"].unique())
    split = split_subjects(subjects, args.seed)
    print(f"NTHU: {len(frame_nthu)} frames, {len(subjects)} subjects, split={ {k: len(v) for k, v in split.items()} }")

    if "loso" in split:
        fold_rows, predictions = evaluate_loso(x_nthu, frame_nthu, args.seed)
        pooled = metrics(frame_nthu["label"].to_numpy(), predictions["pred"].to_numpy(),
                         predictions["prob_drowsy"].to_numpy())
        pooled["macro_f1_mean_fold"] = float(np.mean([row["macro_f1"] for row in fold_rows]))
        pooled["macro_f1_sd_fold"] = float(np.std([row["macro_f1"] for row in fold_rows], ddof=1))
        pooled["macro_f1_ci"] = bootstrap_subjects(
            predictions["subject"].to_numpy(), predictions["label"].to_numpy(),
            predictions["pred"].to_numpy(), predictions["prob_drowsy"].to_numpy(),
            args.bootstrap, args.seed)
        pooled["folds"] = fold_rows
        nthu_result = pooled
    else:
        nthu_result, predictions = evaluate_split(
            x_nthu, frame_nthu, split["train"], split["test"], args.seed, split.get("val"))
        nthu_result["macro_f1_ci"] = bootstrap_subjects(
            predictions["subject"].to_numpy(), predictions["label"].to_numpy(),
            predictions["pred"].to_numpy(), predictions["prob_drowsy"].to_numpy(),
            args.bootstrap, args.seed)
    predictions.to_csv(OUT / "nthu_predictions.csv", index=False)

    x_uta, frame_uta = load_uta(args.uta_cache, args.manifest)
    utha_rows = utha_control(x_uta, frame_uta, args.uta_cache, args.manifest)

    comparison = pd.DataFrame([
        {"dataset": "NTHU-DDD", "mapping": "binary frame",
         **{k: v for k, v in nthu_result.items() if k not in {"confusion", "folds"}}},
        *[{"dataset": row["dataset"], "mapping": row["mapping"],
           **{k: v for k, v in row.items() if k not in {"confusion"}}} for row in utha_rows],
    ])
    comparison.to_csv(OUT / "comparison.csv", index=False)
    (OUT / "nthu_metrics.json").write_text(
        json.dumps({"nthu": nthu_result, "uta": utha_rows}, indent=2, ensure_ascii=False),
        encoding="utf-8")

    make_figure(nthu_result, utha_rows, "FigureW16_5_external")
    pd.DataFrame([
        {"series": "NTHU-DDD", "metric": "macro_f1", "value": nthu_result["macro_f1"]},
        {"series": "NTHU-DDD", "metric": "auc", "value": nthu_result.get("auc", np.nan)},
        *[{"series": f"UTA {row['mapping']}", "metric": "macro_f1", "value": row["macro_f1"]}
          for row in utha_rows],
        *[{"series": f"UTA {row['mapping']}", "metric": "auc", "value": row.get("auc", np.nan)}
          for row in utha_rows],
    ]).to_csv(SRC / "FigureW16_5_external.csv", index=False)

    print(json.dumps({"nthu": {k: v for k, v in nthu_result.items()
                               if k not in {"folds"}}, "uta": utha_rows},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
