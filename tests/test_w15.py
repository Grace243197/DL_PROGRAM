from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import summarize_w15 as w15
from scripts.build_augmix_cache import train_counts

ROOT = Path(__file__).resolve().parents[1]


def test_reproduction_and_paired_deltas():
    tables = w15.prior_tables()
    t = tables["priors"].set_index("condition")
    assert len(t) == 11 and len(tables["importance"]) == 34
    assert abs(t.loc["full", "recheck_minus_original"]) < .001
    for col in ["delta", "recheck_delta"]:
        assert t.filter(like="leave_out_", axis=0).nsmallest(2, col).index.tolist() == [
            "leave_out_head_pose", "leave_out_mouth"]
    np.testing.assert_allclose(t.delta_sd, t[["delta_42", "delta_43", "delta_44"]].std(axis=1))


def test_fusion_differences_use_the_same_seed():
    t = w15.fusion_tables()
    assert len(t["fusion_seeds"]) == 30
    d = t["fusion"].set_index(["cell", "label"])
    assert d.loc[("gru_prior", "blur"), "delta"] == pytest.approx(-.059264287)
    assert d.loc[("gru_prior", "blur"), "film_wins"] == 0
    assert d.loc[("frame_prior", "clean"), "film_wins"] == 3


@pytest.mark.parametrize("bad", ["duplicate", "missing", "wrong_split"])
def test_invalid_fusion_grid_fails(bad):
    film = pd.read_csv(w15.EXP / "w14/corruption_eval.csv")
    concat = pd.read_csv(w15.EXP / "w15/concat/corruption_eval.csv")
    if bad == "missing":
        concat = concat.iloc[:-1]
    elif bad == "duplicate":
        concat = pd.concat([concat, concat.iloc[:1]])
    else:
        concat.loc[0, "split"] = "val"
    with pytest.raises(ValueError, match="concat"):
        w15.fusion_pairs(film, concat)


def test_error_inventory_and_exception():
    t = w15.error_tables()
    subjects = t["subjects"].set_index("subject_id")
    assert subjects.windows.sum() == 3323
    assert subjects.index[subjects.rf_prior_rate >= subjects.gru_prior_rate].tolist() == ["54"]
    assert t["errors"].seed.tolist() == [44, 42, 42, 42, 42]
    assert len(t["cases"]) == len(t["directions"]) == 30
    totals = t["overlap"].sum(numeric_only=True)
    assert totals.both_wrong == 1332 and totals.all_five_wrong == 1007
    assert totals.rf_only_wrong + totals.both_wrong == 1798
    assert totals.gru_prior_only_wrong + totals.both_wrong == 2489


def test_mislabeled_window_fails_even_if_totals_match():
    errors = pd.read_csv(w15.EXP / "w15/rf_errors.csv", dtype={"subject_id": str})
    errors.loc[0, "video_key"] = "unknown"
    with pytest.raises(ValueError, match="identity"):
        w15.checked_errors(w15.test_windows(), errors, {})


def test_augmix_metadata_only_counts_training():
    index = pd.DataFrame({"split": ["val", "train", "train", "test"]})
    assignment = np.asarray(["original", "low_light", "original", "original"])
    assert train_counts(index, assignment) == {"original": 1, "low_light": 1}
    actual = pd.read_csv(w15.EXP / "corruption/train_counts.csv").set_index("regime")
    assert actual.sum(axis=1).eq(15609).all()
    assert actual.loc["uniform5", "original"] == 3148


def test_canonical_tables_match_seed_exports():
    folder = w15.EXP / "corruption"
    raw = pd.read_csv(folder / "eval_main_clean_models.csv")
    portable = pd.read_csv(ROOT / "figures/w14/source_data/evaluation_by_seed.csv")
    idx = ["cell", "condition", "seed"]
    clean = portable.query("regime == 'clean'").set_index(idx).sort_index()
    assert len(clean) == 60
    pd.testing.assert_series_equal(clean.macro_f1, raw.set_index(idx).sort_index().macro_f1)
    grouped = raw.groupby(idx[:2]).macro_f1.mean()
    summary = pd.read_csv(folder / "eval_main_clean_models_summary.csv").set_index(idx[:2])
    np.testing.assert_allclose(grouped, summary.loc[grouped.index].macro_f1_mean)
    prior = pd.read_csv(ROOT / "figures/w14/source_data/prior_ablation_by_seed.csv")
    pivot = prior.pivot(index=idx, columns="prior_mode", values="macro_f1")
    delta = (pivot.real - pivot.zero).groupby(level=idx[:2]).mean()
    report = pd.read_csv(folder / "prior_reliance_summary.csv").set_index(idx[:2])
    np.testing.assert_allclose(delta, report.loc[delta.index].prior_delta_mean)
    matched = pd.read_csv(folder / "augmix_uniform5/comparison.csv").set_index(idx[:2])
    uniform = portable.query("regime == 'uniform5'").groupby(idx[:2]).macro_f1.mean()
    np.testing.assert_allclose(uniform, matched.loc[uniform.index].macro_f1_augmix)
    regimes = pd.read_csv(folder / "mix_sensitivity.csv")
    assert len(regimes.drop_duplicates(["regime", *idx[:2]])) == len(regimes) == 60
    np.testing.assert_allclose(regimes.delta_augmix - regimes.delta_clean_trained,
                               regimes.delta_gap, atol=1e-10)


def test_offline_browser_preserves_correct_cases_and_confidence():
    from scripts.build_w15_browser import source_rows

    rows = source_rows()
    assert len(rows) == len({row[4] for row in rows}) == 3323
    assert sum(all(row[5]) for row in rows) == 1007
    for index, count in [(0, 37), (4, 1839)]:
        errors = [r[5][index] for r in rows if r[5][index] is not None]
        assert sum(confidence >= .90 for _, confidence in errors) == count
