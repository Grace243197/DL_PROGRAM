"""Leave-one-subject-out internal probe on UTA-RLDD.

The primary subject-disjoint split holds out nine fixed subjects.  This
script asks a stricter question on the same frozen cache: for every one of
the 60 subjects, fit the probe on the other 59 subjects and predict the
held-out subject.  Pooling all 60 held-out predictions gives a
subject-disjoint estimate that does not depend on which nine people happened
to be in the test split; the per-subject scores also show the spread.

Two probes are run:
  visual_lr  StandardScaler + logistic regression on masked-mean visual features
  prior_rf   Random Forest on the 34 window priors (the W13 baseline recipe)

The trained CNN heads are not retrained; this is a representation probe, not
a replacement for the 2x2 results.

Outputs
-------
experiments/w16/loso/uta_loso_summary.json
experiments/w16/loso/uta_loso_per_subject.csv
figures/w16/FigureW16_6_uta_loso.{pdf,png}
figures/source_data/FigureW16_6_uta_loso.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.report_figure_style import PALETTE, apply_style

CACHE = ROOT / "features" / "mobilenet_v3_small_16x576"
OUT = ROOT / "experiments" / "w16" / "loso"
FIG = ROOT / "figures" / "w16"
SRC = ROOT / "figures" / "source_data"
LABELS = [0, 5, 10]
CLASS_NAMES = ["alert", "low_vigilant", "drowsy"]
SEED = 20261105


def load_cache() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    index = pd.read_csv(CACHE / "index.csv", dtype={"subject_id": str})
    index["subject_id"] = index["subject_id"].str.zfill(2)
    features = np.load(CACHE / "features.npy", mmap_mode="r")
    mask = np.load(CACHE / "valid_mask.npy", mmap_mode="r")
    priors = np.load(CACHE / "priors.npy").astype(np.float32)
    if not (len(index) == len(features) == len(mask) == len(priors)):
        raise SystemExit("cache files are not aligned")
    visual = np.empty((len(index), features.shape[-1]), dtype=np.float32)
    for start in range(0, len(index), 2048):
        end = min(len(index), start + 2048)
        frames = np.asarray(features[start:end], dtype=np.float32)
        weights = np.asarray(mask[start:end], dtype=np.float32)[..., None]
        total = np.maximum(weights.sum(axis=1), 1.0)
        visual[start:end] = (frames * weights).sum(axis=1) / total
    return visual, priors, index


def make_probe(name: str):
    if name == "visual_lr":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced",
                               solver="lbfgs"),
        )
    if name == "prior_rf":
        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                   class_weight="balanced_subsample",
                                   random_state=42, n_jobs=-1),
        )
    raise SystemExit(f"unknown probe: {name}")


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=LABELS)),
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "recall_alert": float(recall_score(y_true, y_pred, labels=[0], average=None)[0]),
        "recall_low": float(recall_score(y_true, y_pred, labels=[5], average=None)[0]),
        "recall_drowsy": float(recall_score(y_true, y_pred, labels=[10], average=None)[0]),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "confusion": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def per_subject(y_true: np.ndarray, y_pred: np.ndarray, subjects: np.ndarray) -> pd.DataFrame:
    rows = []
    for subject in sorted(set(subjects)):
        selected = subjects == subject
        rows.append({
            "subject": subject,
            "n": int(selected.sum()),
            "macro_f1": float(f1_score(y_true[selected], y_pred[selected],
                                       average="macro", labels=LABELS)),
            "accuracy": float(np.mean(y_true[selected] == y_pred[selected])),
        })
    return pd.DataFrame(rows)


def bootstrap_subjects(y_true: np.ndarray, y_pred: np.ndarray, subjects: np.ndarray,
                       rounds: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    unique = np.asarray(sorted(set(subjects)))
    values = []
    for _ in range(rounds):
        picked = rng.choice(unique, size=len(unique), replace=True)
        index = np.concatenate([np.flatnonzero(subjects == subject) for subject in picked])
        values.append(f1_score(y_true[index], y_pred[index], average="macro", labels=LABELS))
    return {"low": float(np.percentile(values, 2.5)),
            "high": float(np.percentile(values, 97.5)),
            "rounds": int(rounds)}


def run_loso(X: np.ndarray, y: np.ndarray, subjects: np.ndarray, name: str) -> dict:
    unique = sorted(set(subjects))
    predictions = np.empty_like(y)
    per_fold = []
    started = time.time()
    for position, subject in enumerate(unique, 1):
        train = subjects != subject
        test = subjects == subject
        model = make_probe(name).fit(X[train], y[train])
        predictions[test] = model.predict(X[test])
        fold = metrics(y[test], predictions[test])
        per_fold.append({"subject": subject, **fold})
        if position % 10 == 0 or position == len(unique):
            print(f"  {name}: {position}/{len(unique)} subjects "
                  f"({time.time() - started:.0f}s)", flush=True)
    pooled = metrics(y, predictions)
    pooled["bootstrap_95ci"] = bootstrap_subjects(y, predictions, subjects, 1000, SEED)
    table = per_subject(y, predictions, subjects)
    pooled["per_subject_mean"] = float(table["macro_f1"].mean())
    pooled["per_subject_sd"] = float(table["macro_f1"].std(ddof=1))
    pooled["per_subject_median"] = float(table["macro_f1"].median())
    pooled["per_subject_min"] = float(table["macro_f1"].min())
    pooled["per_subject_max"] = float(table["macro_f1"].max())
    pooled["per_subject_min_subject"] = str(table.loc[table["macro_f1"].idxmin(), "subject"])
    pooled["per_subject_max_subject"] = str(table.loc[table["macro_f1"].idxmax(), "subject"])
    return {"pooled": pooled, "per_subject": table.to_dict("records")}


def run_official(X: np.ndarray, y: np.ndarray, index: pd.DataFrame, name: str) -> dict:
    train = (index["split"] == "train").to_numpy()
    test = (index["split"] == "test").to_numpy()
    model = make_probe(name).fit(X[train], y[train])
    predictions = model.predict(X[test])
    result = metrics(y[test], predictions)
    result["bootstrap_95ci"] = bootstrap_subjects(
        y[test], predictions, index.loc[test, "subject_id"].to_numpy(), 1000, SEED)
    table = per_subject(y[test], predictions, index.loc[test, "subject_id"].to_numpy())
    result["per_subject"] = table.to_dict("records")
    return result


def make_figure(summary: dict, path_stem: str) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6),
                             gridspec_kw={"width_ratios": [1.35, 1.0]})
    colors = {"visual_lr": PALETTE["blue_main"], "prior_rf": "#D55E00"}
    labels = {"visual_lr": "Visual LR (576-d)", "prior_rf": "RF-Prior (34-d)"}
    ax = axes[0]
    for probe in ("visual_lr", "prior_rf"):
        values = np.sort(np.asarray(summary[probe]["loso_values"]))
        ax.plot(np.linspace(0, 1, len(values)), values, color=colors[probe],
                linewidth=1.4, label=f"{labels[probe]} LOSO")
        official = np.asarray(summary[probe]["official_values"])
        x = np.linspace(0.05, 0.95, len(official))
        ax.scatter(x, np.sort(official), s=12, facecolor="white",
                   edgecolor=colors[probe], zorder=3)
    ax.set_xlabel("Subjects sorted by Macro-F1 (quantile)")
    ax.set_ylabel("Per-subject Macro-F1")
    ax.set_ylim(0, 1.0)
    ax.set_title("Per-subject spread (points: official 9-subject test)")
    ax.legend(loc="upper left")

    ax = axes[1]
    names = ["visual_lr", "prior_rf"]
    x = np.arange(len(names))
    width = 0.35
    official = [summary[p]["official"]["macro_f1"] for p in names]
    loso = [summary[p]["loso"]["macro_f1"] for p in names]
    ax.bar(x - width / 2, official, width, color=PALETTE["blue_soft"], label="Official 42/9/9")
    ax.bar(x + width / 2, loso, width, color=PALETTE["blue_main"], label="60-fold LOSO")
    ci_low = [summary[p]["loso"]["bootstrap_95ci"]["low"] for p in names]
    ci_high = [summary[p]["loso"]["bootstrap_95ci"]["high"] for p in names]
    ax.errorbar(x + width / 2, loso,
                yerr=[np.array(loso) - ci_low, np.array(ci_high) - np.array(loso)],
                fmt="none", ecolor=PALETTE["neutral_dark"], capsize=3, linewidth=0.8)
    for index, value in enumerate(loso):
        ax.text(x[index] + width / 2, value + 0.02, f"{value:.3f}", ha="center", fontsize=7)
    for index, value in enumerate(official):
        ax.text(x[index] - width / 2, value + 0.02, f"{value:.3f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(["Visual LR", "RF-Prior"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Pooled Macro-F1")
    ax.set_title("Pooled: official split vs LOSO")
    ax.legend(loc="upper right")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(FIG / f"{path_stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    global CACHE
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--probes", nargs="+", default=["visual_lr", "prior_rf"])
    args = parser.parse_args()
    CACHE = args.cache
    args.output_dir.mkdir(parents=True, exist_ok=True)
    SRC.mkdir(parents=True, exist_ok=True)

    visual, priors, index = load_cache()
    y = index["label"].astype(int).to_numpy()
    subjects = index["subject_id"].to_numpy()
    data = {"visual_lr": visual, "prior_rf": priors}

    summary = {}
    per_subject_rows = []
    for probe in args.probes:
        print(f"probe: {probe}", flush=True)
        loso = run_loso(data[probe], y, subjects, probe)
        official = run_official(data[probe], y, index, probe)
        summary[probe] = {
            "loso": loso["pooled"],
            "official": official,
            "loso_values": [row["macro_f1"] for row in loso["per_subject"]],
            "official_values": [row["macro_f1"] for row in official["per_subject"]],
        }
        for row in loso["per_subject"]:
            per_subject_rows.append({"probe": probe, "split": "loso", **row})
        for row in official["per_subject"]:
            per_subject_rows.append({"probe": probe, "split": "official_test", **row})

    (args.output_dir / "uta_loso_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(per_subject_rows).to_csv(
        args.output_dir / "uta_loso_per_subject.csv", index=False)
    make_figure(summary, "FigureW16_6_uta_loso")
    rows = []
    for probe in args.probes:
        rows.append({"probe": probe, "split": "official_42_9_9", "metric": "macro_f1",
                     "value": summary[probe]["official"]["macro_f1"]})
        rows.append({"probe": probe, "split": "loso_60", "metric": "macro_f1",
                     "value": summary[probe]["loso"]["macro_f1"]})
    pd.DataFrame(rows).to_csv(SRC / "FigureW16_6_uta_loso.csv", index=False)

    for probe in args.probes:
        o = summary[probe]["official"]
        l = summary[probe]["loso"]
        print(f"{probe}: official={o['macro_f1']:.3f} "
              f"loso={l['macro_f1']:.3f} "
              f"CI=({l['bootstrap_95ci']['low']:.3f},"
              f"{l['bootstrap_95ci']['high']:.3f}) "
              f"per-subject={l['per_subject_mean']:.3f}"
              f"±{l['per_subject_sd']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
