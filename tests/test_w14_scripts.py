from __future__ import annotations

import numpy as np

from scripts.ablate_prior_groups import build_groups
from scripts.extract_corruption_cache import corrupt_frames


def _frames() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(2, 160, 160, 3), dtype=np.uint8)


def test_low_light_darkens_and_keeps_shape():
    frames = _frames()
    out = corrupt_frames(frames, "low_light")
    assert out.shape == frames.shape
    assert out.dtype == np.uint8
    assert out.max() <= frames.max()
    assert np.all(out <= frames)


def test_blur_keeps_shape_and_changes_pixels():
    frames = _frames()
    out = corrupt_frames(frames, "blur")
    assert out.shape == frames.shape
    assert out.dtype == np.uint8
    assert not np.array_equal(out, frames)


def test_eye_occlusion_only_masks_the_eye_band():
    frames = _frames()
    out = corrupt_frames(frames, "eye_occlusion")
    assert np.all(out[:, 38:82, 18:142] == 0)
    assert np.array_equal(out[:, :38], frames[:, :38])
    assert np.array_equal(out[:, 82:], frames[:, 82:])


def test_mouth_occlusion_only_masks_the_mouth_band():
    frames = _frames()
    out = corrupt_frames(frames, "mouth_occlusion")
    assert np.all(out[:, 92:132, 52:118] == 0)
    assert np.array_equal(out[:, :92], frames[:, :92])
    assert np.array_equal(out[:, 132:], frames[:, 132:])


def test_randomized_occlusions_are_seed_deterministic():
    frames = _frames()
    for corruption in ("eye_occlusion_rand", "mouth_occlusion_rand", "noise_block"):
        first = corrupt_frames(frames, corruption, np.random.default_rng(7))
        second = corrupt_frames(frames, corruption, np.random.default_rng(7))
        third = corrupt_frames(frames, corruption, np.random.default_rng(8))
        assert first.shape == frames.shape
        assert first.dtype == np.uint8
        assert np.array_equal(first, second)
        assert not np.array_equal(first, third)


def test_randomized_eye_occlusion_is_not_the_fixed_black_band():
    frames = _frames()
    out = corrupt_frames(frames, "eye_occlusion_rand", np.random.default_rng(0))
    # The fixed band zeroes the whole region; the randomized patch should not.
    assert not np.all(out[:, 38:82, 18:142] == 0)


def test_prior_groups_partition_every_feature_exactly_once():
    features = ["detection_failure_rate", "ecr_sampled",
                "blink_events_sampled", "yawn_events_sampled"]
    for axis in ("pitch", "yaw", "roll", "ear", "mar"):
        features += [f"{axis}_{suffix}" for suffix in
                     ("valid_ratio", "mean", "std", "min", "max", "trend_per_s")]
    groups = build_groups(features)
    assigned = [column for columns in groups.values() for column in columns]
    assert len(assigned) == len(features)
    assert set(assigned) == set(features)
    assert len(groups["head_pose"]) == 18
    assert len(groups["eye"]) == 6
    assert len(groups["mouth"]) == 6
    assert len(groups["events"]) == 3
    assert groups["quality"] == ["detection_failure_rate"]
