"""W16 binary probes. Train-only fitting, participant-level inference, no neural tuning."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / "features/mobilenet_v3_small_16x576"
OUT = ROOT / "reports/w16/tables"
METRICS = ("macro_f1", "auc", "balanced_accuracy", "recall_alert", "recall_drowsy", "qwk")
SCHEMES = ("low_as_alert", "low_as_drowsy", "endpoints_only")
SEEDS = (42, 43, 44)
BOOT_SEED = 20261105


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_index(index):
    require(index.subject_id.notna().all() and index.video_key.notna().all(), "missing identities")
    require(not index.duplicated(["video_key", "window_index"]).any(), "duplicate window")
    require(set(index.split) == {"train", "val", "test"}, "need train, val, test partitions")
    require(index.groupby("subject_id").split.nunique().eq(1).all(), "participant leakage")
    require(index.groupby("video_key").subject_id.nunique().eq(1).all(), "video leakage")


def load_cache(folder, external=False):
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    index = pd.read_csv(folder / "index.csv", dtype={"subject_id": str, "video_key": str})
    validate_index(index)
    require(np.array_equal(index.cache_row, np.arange(len(index))), "incorrect cache order")
    cols = meta["prior_columns"]
    require(len(cols) == len(set(cols)) == 34, "unexpected prior columns")
    if external:
        require(meta.get("dataset") == "NTHU-DDD", "expected NTHU-DDD metadata")
        require(set(index.label) == {0, 1}, "expected binary labels")
    else:
        require(set(index.label) == {0, 5, 10}, "expected UTA labels")
    priors = np.load(folder / "priors.npy")
    masks = np.load(folder / "valid_mask.npy")
    features = np.load(folder / "features.npy", mmap_mode="r")
    n = len(index)
    require(features.shape == (n, 16, 576) and masks.shape == (n, 16), "feature/mask alignment")
    require(priors.shape == (n, 34) and np.allclose(index[cols].to_numpy(), priors,
                                                   equal_nan=True, atol=1e-6), "prior alignment")
    require(masks.dtype == bool and np.allclose(1 - masks.mean(1), index.detection_failure_rate),
            "invalid face-detection status")
    keep = index.detection_failure_rate.le(.10)
    ix = index.loc[keep].copy()
    validate_index(ix)
    visual = np.empty((n, 576), dtype="float32")
    for start in range(0, n, 256):
        part = slice(start, start + 256)
        valid = masks[part, :, None]
        block = np.where(valid, features[part], 0).astype(np.float32)
        visual[part] = block.sum(1) / np.maximum(1, valid.sum(1))
    require(np.isfinite(visual[keep]).all(), "non-finite visual feature")
    print(folder.name, "before QC", index.split.value_counts().to_dict(),
          "after QC", ix.split.value_counts().to_dict(), flush=True)
    return ix, {"linear_visual": visual, "rf_prior": priors}, cols


def select(index, split, scheme):
    part = index[index.split == split]
    if scheme == "endpoints_only":
        part = part[part.label != 5]
    if scheme == "native":
        require(set(part.label) == {0, 1}, "external split is missing a binary class")
        y = part.label.to_numpy(dtype=int)
    else:
        require(scheme in SCHEMES and set(part.label) <= {0, 5, 10}, "invalid UTA mapping")
        y = (part.label >= (5 if scheme == "low_as_drowsy" else 10)).to_numpy(dtype=int)
    require(len(np.unique(y)) == 2, "missing class")
    return part, y


def subject_weights(ids, draws=1000, seed=BOOT_SEED):
    n = len(np.unique(ids))
    require(n >= 2 and draws > 0, "need at least two test subjects and one draw")
    rng = np.random.default_rng(seed)
    return np.vstack([np.ones(n, dtype=int), rng.multinomial(n, [1 / n] * n, size=draws)])


def weighted_metrics(y, probability, ids, weights):
    """Compute pooled window scores for each draw of whole subjects, ties at half credit."""
    y, p = np.asarray(y, int), np.asarray(probability)
    require(set(y) == {0, 1} and np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all(),
            "invalid labels or scores")
    subjects, inv = np.unique(ids, return_inverse=True)
    n = len(subjects)
    pred = (p > .5).astype(int)
    counts = np.bincount(inv * 4 + 2 * y + pred, minlength=n * 4).reshape(n, 4)
    tn, fp, fn, tp = (weights @ counts).astype(float).T
    # Each pair of subjects contributes a fixed number of concordant positive/negative pairs.
    wins = np.zeros((n, n))
    for j in range(n):
        neg = np.sort(p[(inv == j) & (y == 0)])
        for i in range(n):
            pos = p[(inv == i) & (y == 1)]
            wins[i, j] = sum(np.searchsorted(neg, pos, side=s).sum()
                             for s in ("left", "right")) / 2
    both = ((tp + fn) > 0) & ((tn + fp) > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = tn / (2 * tn + fn + fp) + tp / (2 * tp + fn + fp)
        auc = ((weights @ wins) * weights).sum(1) / ((tp + fn) * (tn + fp))
        r0, r1 = tn / (tn + fp), tp / (tp + fn)
        total = tn + fp + fn + tp
        expected = (tn + fp) * (tp + fp) + (tp + fn) * (tn + fn)
        kappa = 1 - (fp + fn) * total / expected
    return np.column_stack([f1, auc, (r0 + r1) / 2, r0, r1, kappa])[both]


def estimator(name, seed):
    if name == "rf_prior":
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                             RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                    class_weight="balanced_subsample",
                                                    n_jobs=-1, random_state=seed))
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=1., max_iter=2000, class_weight="balanced", solver="lbfgs"))


def evaluate(train_cache, test_cache, train_scheme, test_scheme, experiment, draws):
    require(train_cache[2] == test_cache[2], "train/test feature columns differ")
    train, y = select(train_cache[0], "train", train_scheme)
    val, vy = select(train_cache[0], "val", train_scheme)
    test, ty = select(test_cache[0], "test", test_scheme)
    ids = test.subject_id.to_numpy()
    weights = subject_weights(ids, draws)
    details, summaries = [], []
    for name, x in train_cache[1].items():
        source = x[train.cache_row]
        target = test_cache[1][name][test.cache_row]
        all_scores = []
        seeds = SEEDS if name == "rf_prior" else (None,)
        for seed in seeds:
            with threadpool_limits(limits=2, user_api="blas"):
                model = estimator(name, seed).fit(source, y)
                prob = model.predict_proba(target)[:, 1]
                vp = model.predict_proba(x[val.cache_row])[:, 1]
            scores = weighted_metrics(ty, prob, ids, weights)
            val_scores = weighted_metrics(vy, vp, val.subject_id,
                                          np.ones((1, val.subject_id.nunique()), int))
            all_scores.append(scores)
            details.append(dict(protocol=experiment, mapping=train_scheme, model=name,
                                seed=seed if seed is not None else "deterministic",
                                val_f1=val_scores[0, 0], **dict(zip(METRICS, scores[0]))))
        mean = np.mean(all_scores, axis=0)
        require(len(mean) > 1, "no valid two-class bootstrap draws")
        ci = np.quantile(mean[1:], [.025, .975], axis=0)
        row = dict(protocol=experiment, mapping=train_scheme, model=name, fits=len(seeds),
                   n_train=len(y), n_val=len(vy), n_test=len(ty), n_subjects=len(set(ids)),
                   test_alert=int(sum(ty == 0)), test_drowsy=int(sum(ty)), draws=len(mean) - 1)
        for j, key in enumerate(METRICS):
            row[key], row[key + "_lo"], row[key + "_hi"] = mean[0, j], ci[0, j], ci[1, j]
        summaries.append(row)
        print(experiment, train_scheme, name, "F1 %.4f AUC %.4f BA %.4f" % tuple(mean[0, :3]),
              flush=True)
    return details, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uta-cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--nthu-cache", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()
    uta = load_cache(args.uta_cache)
    jobs = [(uta, uta, scheme, scheme, "uta_internal") for scheme in SCHEMES]
    prefix = "uta"
    if args.nthu_cache:
        nthu = load_cache(args.nthu_cache, external=True)
        jobs = [(nthu, nthu, "native", "native", "nthu_internal")]
        jobs.extend((uta, nthu, scheme, "native", "uta_to_nthu") for scheme in SCHEMES)
        prefix = "nthu"
    detail, results = [], []
    for job in jobs:
        rows, summary = evaluate(*job, args.draws)
        detail.extend(rows)
        results.extend(summary)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    for stem, rows in [("seeds", detail), ("summary", results)]:
        pd.DataFrame(rows).to_csv(args.output_dir / f"{prefix}_binary_{stem}.csv",
                                  index=False, float_format="%.9f", lineterminator="\n")


if __name__ == "__main__":
    main()
