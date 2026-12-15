import numpy as np

from scripts.uta_loso_probe import bootstrap_subjects, metrics, per_subject


def test_loso_metrics_and_per_subject() -> None:
    y = np.array([0, 5, 10, 0, 5, 10])
    pred = np.array([0, 5, 10, 0, 10, 10])
    subjects = np.array(["a", "a", "a", "b", "b", "b"])

    result = metrics(y, pred)
    assert result["n"] == 6
    assert 0.0 <= result["macro_f1"] <= 1.0
    assert sum(result["confusion"][0]) == 2

    table = per_subject(y, pred, subjects)
    assert len(table) == 2
    assert set(table["subject"]) == {"a", "b"}

    interval = bootstrap_subjects(y, pred, subjects, rounds=20, seed=0)
    assert interval["low"] <= interval["high"]
    assert interval["rounds"] == 20
