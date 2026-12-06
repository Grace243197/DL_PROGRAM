from __future__ import annotations

import numpy as np
import pytest

from src.data.augmix import CORRUPTION_MIXES, assign_conditions, resolve_mix
from src.data.corruptions import CORRUPTIONS


def test_presets_cover_every_condition_and_normalize() -> None:
    for name in CORRUPTION_MIXES:
        mix = resolve_mix(name)
        assert set(mix) == set(CORRUPTIONS)
        assert sum(mix.values()) == pytest.approx(1.0)


def test_explicit_mix_can_drop_conditions() -> None:
    mix = resolve_mix("original=3,low_light=1")

    assert mix == {"original": 0.75, "low_light": 0.25}


def test_explicit_mix_rejects_unknown_or_invalid_weights() -> None:
    with pytest.raises(ValueError, match="unknown corruption"):
        resolve_mix("fog=0.5")
    with pytest.raises(ValueError, match="non-negative"):
        resolve_mix("original=-1")
    with pytest.raises(ValueError, match="empty"):
        resolve_mix(" , ")
    with pytest.raises(ValueError, match="name=weight"):
        resolve_mix("original:1")


def test_only_train_rows_are_augmented() -> None:
    splits = ["train"] * 1000 + ["val"] * 100 + ["test"] * 100

    assignment = assign_conditions(splits, resolve_mix("clean50"), seed=7)

    assert len(assignment) == len(splits)
    assert set(assignment[1000:]) == {"original"}
    assert set(assignment[:1000]) <= set(CORRUPTIONS)


def test_assignment_is_reproducible_and_seed_dependent() -> None:
    splits = ["train"] * 2000
    mix = resolve_mix("uniform5")

    first = assign_conditions(splits, mix, seed=42)
    second = assign_conditions(splits, mix, seed=42)
    other = assign_conditions(splits, mix, seed=43)

    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_clean50_keeps_about_half_the_training_rows_clean() -> None:
    splits = ["train"] * 20000

    assignment = assign_conditions(splits, resolve_mix("clean50"), seed=20261105)

    clean_fraction = float(np.mean(assignment == "original"))
    assert 0.47 < clean_fraction < 0.53
    for condition in CORRUPTIONS[1:]:
        fraction = float(np.mean(assignment == condition))
        assert 0.10 < fraction < 0.15


def test_uniform5_matches_the_five_test_conditions() -> None:
    splits = ["train"] * 20000

    assignment = assign_conditions(splits, resolve_mix("uniform5"), seed=20261105)

    for condition in CORRUPTIONS:
        fraction = float(np.mean(assignment == condition))
        assert 0.18 < fraction < 0.22
