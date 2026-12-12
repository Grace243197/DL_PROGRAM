"""Build the W15 evidence tables from tracked exports, without weights or video."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
RF = EXP / "ablation" / "prior_groups_20261203T083627Z.json"
RECHECK = EXP / "ablation" / "prior_groups_cai_20261212.json"
TEST = ROOT / "splits" / "within_subject_split.csv"
SEEDS = [42, 43, 44]
CELLS = ["frame", "frame_prior", "gru", "gru_prior"]
LABELS = ["alert", "low_vigilant", "drowsy"]
CONDITIONS = ["clean", "low_light", "blur", "eye_occlusion", "mouth_occlusion"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scores(data):
    groups = data["feature_groups"]
    expected = ["full"] + [prefix + g for prefix in ("leave_out_", "only_") for g in groups]
    check(set(groups) == {"eye", "mouth", "head_pose", "events", "quality"}, "RF groups")
    features = [f for cols in groups.values() for f in cols]
    check(len(features) == len(set(features)) == 34, "RF feature list")
    rows = []
    for arm in data["results"]:
        name, group = arm["condition"], arm["group"]
        wanted = set(features)
        if name.startswith("leave_out_"):
            wanted -= set(groups[group])
        elif name.startswith("only_"):
            wanted = set(groups[group])
        check(set(arm["features"]) == wanted and arm["n_features"] == len(wanted), name)
        for entry in arm["seeds"]:
            rows.append([name, entry["seed"], entry["test"]["macro_f1"]])
    df = pd.DataFrame(rows, columns=["condition", "seed", "f1"]).pivot(
        index="condition", columns="seed", values="f1")
    check(set(df.index) == set(expected) and list(df) == SEEDS and
          df.ge(0).all().all() and df.le(1).all().all(), "incomplete RF grid")
    return df.loc[expected]


def prior_tables():
    main, repeat = load(RF), load(RECHECK)
    for field in ("feature_groups", "n_windows", "split_column", "rf", "seeds"):
        check(main[field] == repeat[field], "RF reproduction mismatch in " + field)
    a, b = scores(main), scores(repeat)
    out = pd.DataFrame({"n_features": {r["condition"]: r["n_features"] for r in main["results"]}})
    for prefix, frame in [("", a), ("recheck_", b)]:
        delta = frame.subtract(frame.loc["full"], axis=1)
        out[prefix + "f1"] = frame.mean(axis=1)
        out[prefix + "sd"] = frame.std(axis=1)
        out[prefix + "delta"] = delta.mean(axis=1)
        out[prefix + "delta_sd"] = delta.std(axis=1)
        for seed in SEEDS:
            out[f"{prefix}delta_{seed}"] = delta[seed]
    out["recheck_minus_original"] = out.recheck_f1 - out.f1
    imp = pd.read_csv(RF.with_name("prior_importance_20261203T083627Z.csv"))
    imp = imp.loc[imp.condition.eq("full"), ["feature", "mean_importance"]].copy()
    mapping = {f: g for g, cols in main["feature_groups"].items() for f in cols}
    check(len(imp) == 34 and set(imp.feature) == set(mapping) and
          np.isclose(imp.mean_importance.sum(), 1, atol=2e-5), "RF importance")
    imp["group"] = imp.feature.map(mapping)
    return {"priors": out.rename_axis("condition").reset_index(),
            "importance": imp.sort_values("mean_importance", ascending=False)}


def fusion_pairs(film, concat):
    keys = ["cell", "label", "seed"]
    grid = pd.MultiIndex.from_product([["frame_prior", "gru_prior"], CONDITIONS, SEEDS], names=keys)
    pairs = pd.DataFrame(index=grid)
    for name, frame in [("film", film), ("concat", concat)]:
        sub = frame.loc[frame.cell.isin(["frame_prior", "gru_prior"])]
        series = sub.set_index(keys).window_macro_f1
        check(sub.split.eq("test").all() and series.index.is_unique and
              len(series) == len(grid) and series.reindex(grid).between(0, 1).all(),
              name + " needs one test result per model, condition and seed")
        pairs[name] = series
    pairs["delta"] = pairs.film - pairs.concat
    return pairs.reset_index()


def fusion_tables():
    pairs = fusion_pairs(pd.read_csv(EXP / "w14/corruption_eval.csv"),
                         pd.read_csv(EXP / "w15/concat/corruption_eval.csv"))
    out = pairs.groupby(["cell", "label"], sort=False).agg(
        film=("film", "mean"), film_sd=("film", "std"), concat=("concat", "mean"),
        concat_sd=("concat", "std"), delta=("delta", "mean"), delta_sd=("delta", "std"),
        film_wins=("delta", lambda x: (x > 0).sum()), n=("seed", "size"))
    return {"fusion_seeds": pairs, "fusion": out.reset_index()}


def test_windows():
    # The filename describes a second split. Only the official subject_split is used.
    index = pd.read_csv(TEST, dtype={"subject_id": str})
    check(index.npz_path.is_unique and index.groupby("subject_id").subject_split.nunique().eq(1).all()
          and index.subject_split.value_counts().to_dict() == load(RF)["n_windows"], "split mismatch")
    df = index[index.subject_split.eq("test")].set_index("npz_path")
    check(df.video_key.nunique() == 27 and df.subject_id.nunique() == 9 and
          set(df.class_name) == set(LABELS), "test inventory")
    return df


def checked_errors(test, errors, summary):
    e = errors.set_index("npz_path")
    check(e.index.is_unique and e.index.isin(test.index).all(), "duplicate or unknown test window")
    truth = test.loc[e.index]
    check(e.split.eq("test").all() and e.correct.eq(False).all() and
          e.true_name.eq(truth.class_name).all() and e.video_key.eq(truth.video_key).all() and
          e.subject_id.eq(truth.subject_id).all() and e.true_name.ne(e.pred_name).all(),
          "error identity or label mismatch")
    probs = e[["p_alert", "p_low", "p_drowsy"]].to_numpy()
    check((probs >= 0).all() and np.allclose(probs.sum(axis=1), 1, atol=2e-6)
          and np.allclose(probs.max(axis=1), e.confidence, atol=2e-6)
          and np.array_equal(np.array(LABELS)[probs.argmax(axis=1)], e.pred_name),
          "invalid class probabilities")
    pairs = (e.true_name + "->" + e.pred_name).value_counts().to_dict()
    check(len(test) == summary["n_test_windows"] and len(e) == summary["n_errors"] and
          len(test) - len(e) == summary["n_correct"] and pairs == summary["errors_by_pair"] and
          e.subject_id.value_counts().to_dict() == summary["errors_by_subject"], "JSON disagrees")
    return e


def rf_selected_seed(test, errors):
    results = load(ROOT / "results/rf_prior_full_20261107T132621Z.json")["seeds"]
    chosen = max(results, key=lambda item: item["val"]["macro_f1"])
    prediction = test.class_name.copy()
    prediction.loc[errors.index] = errors.pred_name
    matrix = pd.crosstab(test.class_name, prediction.rename("prediction")).reindex(
        index=LABELS, columns=LABELS, fill_value=0)
    check(matrix.values.tolist() == chosen["test"]["confusion_matrix"],
          "RF errors do not match the validation-selected fitted model")
    return chosen["seed"]


def fitted_errors(test):
    for cell in ["rf_prior"] + CELLS:
        folder = EXP / "w15"
        if cell == "rf_prior":
            csv, js = folder / "rf_errors.csv", folder / "rf_error_summary.json"
        else:
            folder = folder / "cnn_errors"
            csv = folder / f"{cell}_seed42_errors.csv"
            js = folder / f"{cell}_seed42_summary.json"
        summary = load(js)
        e = checked_errors(test, pd.read_csv(csv, dtype={"subject_id": str}), summary)
        seed = rf_selected_seed(test, e) if cell == "rf_prior" else summary["seed"]
        check(seed == (44 if cell == "rf_prior" else 42), "wrong model seed")
        suffix = "" if cell == "rf_prior" else f"_seed{seed}"
        cal = load(EXP / "w16/calibration" / f"{cell}{suffix}_test.json")
        check(cal["n"] == len(test) and np.isclose(cal["accuracy"], 1 - len(e) / len(test)),
              "calibration and errors refer to different runs")
        yield cell, seed, e


def error_tables():
    test = test_windows()
    subjects = test.groupby("subject_id").size().to_frame("windows")
    by_pair, cases, totals = [], [], []
    wrong = pd.DataFrame(index=test.index)
    for cell, seed, e in fitted_errors(test):
        wrong[cell] = test.index.isin(e.index)
        subjects[cell + "_errors"] = e.subject_id.value_counts().reindex(subjects.index, fill_value=0)
        subjects[cell + "_rate"] = subjects[cell + "_errors"] / subjects.windows
        totals.append([cell, seed, len(test), len(e), len(e) / len(test),
                       e.confidence.mean(), e.confidence.ge(.9).sum()])
        for (true, pred), group in e.groupby(["true_name", "pred_name"]):
            n = int(test.class_name.eq(true).sum())
            by_pair.append([cell, true, pred, len(group), n, len(group) / n])
            # One traceable, deterministic high-confidence example per error direction.
            path = group.sort_index().confidence.idxmax()
            cases.append([cell, true, pred, group.at[path, "confidence"],
                          test.at[path, "subject_id"], test.at[path, "video_key"],
                          test.at[path, "window_index"], path])
    overlap = test[["class_name"]].copy()
    r, g = wrong.rf_prior, wrong.gru_prior
    overlap["both_correct"] = ~r & ~g
    overlap["rf_only_wrong"] = r & ~g
    overlap["gru_prior_only_wrong"] = ~r & g
    overlap["both_wrong"] = r & g
    overlap["all_five_wrong"] = wrong.all(axis=1)
    return {
        "subjects": subjects.reset_index(),
        "errors": pd.DataFrame(totals, columns=["cell", "seed", "windows", "errors", "rate",
                                                 "mean_wrong_confidence", "wrong_conf_ge_90pct"]),
        "directions": pd.DataFrame(by_pair, columns=["cell", "true", "pred", "errors",
                                                      "true_windows", "rate_given_true"]),
        "cases": pd.DataFrame(cases, columns=["cell", "true", "pred", "confidence",
                                               "subject_id", "video_key", "window_index", "npz_path"]),
        "overlap": overlap.groupby("class_name").sum().reset_index(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/w15/tables")
    output = parser.parse_args().output_dir
    tables = {**prior_tables(), **fusion_tables(), **error_tables()}
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False, float_format="%.9f", lineterminator="\n")
        print(f"{name}: {len(frame)} rows")


if __name__ == "__main__":
    main()
