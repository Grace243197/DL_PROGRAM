"""Matched-augmentation condition assignment for the W14 robustness study.

The frozen backbone means visual augmentation cannot be applied inside the
training loop: corrupted features must be generated *before* training.  This
module defines how the training windows are assigned to the five corruption
conditions so that ``build_augmix_cache.py`` can assemble one cache from the
pre-generated condition caches.

Only the ``train`` split is augmented; ``val`` and ``test`` stay clean.  Early
stopping therefore still selects on clean validation Macro-F1, and the test
split is evaluated independently on every condition cache.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .corruptions import CORRUPTIONS


# Named mixing schemes.  ``uniform5`` matches the five test conditions exactly;
# the other presets trade corruption exposure for clean-data retention.
CORRUPTION_MIXES: dict[str, dict[str, float]] = {
    "uniform5": {condition: 1.0 for condition in CORRUPTIONS},
    "clean50": {
        "original": 0.5,
        "low_light": 0.125,
        "motion_blur": 0.125,
        "eye_occlusion": 0.125,
        "mouth_occlusion": 0.125,
    },
    "clean75": {
        "original": 0.75,
        "low_light": 0.0625,
        "motion_blur": 0.0625,
        "eye_occlusion": 0.0625,
        "mouth_occlusion": 0.0625,
    },
}


def resolve_mix(spec: str) -> dict[str, float]:
    """Return a normalized condition distribution for ``spec``.

    ``spec`` is either a preset name (``uniform5``, ``clean50``, ``clean75``)
    or an explicit comma-separated list such as
    ``"original=0.5,low_light=0.5"``.
    """
    if spec in CORRUPTION_MIXES:
        weights = dict(CORRUPTION_MIXES[spec])
    else:
        weights = {}
        for item in spec.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(
                    f"invalid mix item {item!r}; expected name=weight"
                )
            name, raw = item.split("=", 1)
            name = name.strip()
            try:
                weight = float(raw)
            except ValueError as error:
                raise ValueError(f"invalid weight {raw!r} for {name!r}") from error
            if name not in CORRUPTIONS:
                raise ValueError(
                    f"unknown corruption {name!r}; expected one of {CORRUPTIONS}"
                )
            if weight < 0:
                raise ValueError(f"weight for {name!r} must be non-negative")
            weights[name] = weight
        if not weights:
            raise ValueError("mix spec is empty")

    leftover = set(weights) - set(CORRUPTIONS)
    if leftover:
        raise ValueError(f"unknown corruptions in mix: {sorted(leftover)}")
    total = sum(weights.values())
    if total <= 0:
        raise ValueError(f"mix weights sum to {total}; at least one must be positive")
    return {name: weight / total for name, weight in weights.items() if weight > 0}


def assign_conditions(
    splits: Sequence[str],
    mix: Mapping[str, float],
    seed: int,
) -> np.ndarray:
    """Assign one condition per window; only ``train`` rows are augmented.

    The assignment is a deterministic function of ``(splits, mix, seed)`` so
    the augmented cache is reproducible.  Rows in ``val``/``test`` keep the
    clean condition.
    """
    split_array = np.asarray(splits).astype(str)
    output = np.full(split_array.shape, "original", dtype=object)
    train_rows = np.flatnonzero(split_array == "train")
    if train_rows.size == 0:
        return output

    names = list(mix)
    probabilities = np.asarray([mix[name] for name in names], dtype=np.float64)
    probabilities = probabilities / probabilities.sum()
    rng = np.random.RandomState(seed)
    output[train_rows] = rng.choice(names, size=train_rows.size, p=probabilities)
    return output
