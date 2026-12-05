from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from src.data.corruptions import (
    CORRUPTIONS,
    DEFAULT_CORRUPTION_PARAMS,
    corrupt_frame,
    corrupt_frames,
)
from src.model.dataset import WindowDataset


def _gradient_frame() -> np.ndarray:
    y, x = np.mgrid[0:160, 0:160]
    blue = (x * 255 // 159).astype(np.uint8)
    green = (y * 255 // 159).astype(np.uint8)
    red = np.full((160, 160), 128, dtype=np.uint8)
    return np.dstack([blue, green, red])


def test_original_is_identity_for_a_window() -> None:
    frames = np.stack([_gradient_frame(), _gradient_frame()])

    output = corrupt_frames(frames, "original")

    assert output is frames


@pytest.mark.parametrize("condition", CORRUPTIONS)
def test_conditions_preserve_shape_dtype_and_input(condition: str) -> None:
    frames = np.stack([_gradient_frame(), _gradient_frame()])
    original = frames.copy()

    output = corrupt_frames(frames, condition)

    assert output.shape == frames.shape
    assert output.dtype == np.uint8
    assert np.array_equal(frames, original)
    if condition != "original":
        assert output is not frames


def test_unknown_condition_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown corruption"):
        corrupt_frames(np.zeros((1, 160, 160, 3), dtype=np.uint8), "fog")


def test_low_light_darkens_the_image() -> None:
    frame = _gradient_frame()

    output = corrupt_frame(frame, "low_light")

    assert float(output.mean()) < 0.9 * float(frame.mean())


def test_motion_blur_reduces_high_frequency_energy() -> None:
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, size=(160, 160, 3), dtype=np.uint8)

    output = corrupt_frame(frame, "motion_blur")

    before = cv2.Laplacian(frame, cv2.CV_64F).var()
    after = cv2.Laplacian(output, cv2.CV_64F).var()
    assert after < before


def test_eye_occlusion_covers_both_eye_centers() -> None:
    frame = _gradient_frame()

    output = corrupt_frame(frame, "eye_occlusion")

    for center_x, center_y in DEFAULT_CORRUPTION_PARAMS["eye_occlusion"]["centers"]:
        column = int(round(center_x * frame.shape[1]))
        row = int(round(center_y * frame.shape[0]))
        assert np.all(output[row, column] == 0)
    assert np.array_equal(output[0, 0], frame[0, 0])
    assert np.array_equal(output[-1, -1], frame[-1, -1])


def test_mouth_occlusion_covers_the_mouth_center() -> None:
    frame = _gradient_frame()
    center_x, center_y = DEFAULT_CORRUPTION_PARAMS["mouth_occlusion"]["center"]

    output = corrupt_frame(frame, "mouth_occlusion")

    column = int(round(center_x * frame.shape[1]))
    row = int(round(center_y * frame.shape[0]))
    assert np.all(output[row, column] == 0)
    assert np.array_equal(output[0, 0], frame[0, 0])


def test_corruption_is_deterministic() -> None:
    frame = _gradient_frame()

    first = corrupt_frame(frame, "low_light")
    second = corrupt_frame(frame, "low_light")

    assert np.array_equal(first, second)


def test_window_dataset_corrupts_images_but_not_priors(tmp_path) -> None:
    frames = np.stack([_gradient_frame() for _ in range(16)])
    archive = tmp_path / "window.npz"
    np.savez(archive, frames=frames, valid_mask=np.ones(16, dtype=bool))

    row = {"npz_path": str(archive), "split": "test", "label": 0}
    row.update({f"prior_{index}": float(index) for index in range(34)})
    manifest = pd.DataFrame([row])

    clean = WindowDataset(manifest)[0]
    corrupted = WindowDataset(manifest, corruption="eye_occlusion")[0]

    center = DEFAULT_CORRUPTION_PARAMS["eye_occlusion"]["centers"][0]
    column = int(round(center[0] * 160))
    row_index = int(round(center[1] * 160))
    assert not torch.allclose(
        clean.inputs[:, :, row_index, column],
        corrupted.inputs[:, :, row_index, column],
    )
    assert torch.equal(clean.priors, corrupted.priors)
