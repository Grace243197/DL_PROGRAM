"""Deterministic corruption operators for the W14 robustness study.

The operators act on the aligned 160x160 BGR face crops *after* MediaPipe
landmark extraction.  The 34-d window priors are therefore kept clean while
only the visual branch degrades, which is the controlled setting needed to ask
whether the FiLM gate relies more on priors when appearance is corrupted.

Conditions
----------
``original``
    Identity; returns the input array unchanged.
``low_light``
    Gamma darkening followed by CLAHE on the L channel (proposal: gamma +
    CLAHE).
``motion_blur``
    Linear motion-blur kernel of ``length`` pixels at ``angle`` degrees.
``eye_occlusion``
    Filled ellipse over each eye.  With aligned crops the eye centres are
    stable (measured on 120 frames: mean x = 0.356 / 0.645, y = 0.365,
    std <= 0.03 of the crop width), so fixed normalised regions are used.
``mouth_occlusion``
    Filled ellipse over the mouth (measured centre 0.502 / 0.653).

All operators are deterministic: the same frame always yields the same
pixels.  This keeps corrupted feature caches reproducible.
"""

from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np


CORRUPTIONS = (
    "original",
    "low_light",
    "motion_blur",
    "eye_occlusion",
    "mouth_occlusion",
)

# Defaults match ``configs/default.yaml`` and the W14 protocol.  Values are
# expressed in normalised crop coordinates for the occlusion geometry.
DEFAULT_CORRUPTION_PARAMS: dict[str, dict[str, Any]] = {
    "low_light": {"gamma": 2.0, "clahe_clip": 2.0, "clahe_grid": 8},
    "motion_blur": {"length": 15, "angle": 0},
    "eye_occlusion": {
        "centers": ((0.356, 0.365), (0.645, 0.365)),
        "axes": (0.095, 0.055),
        "fill": (0, 0, 0),
    },
    "mouth_occlusion": {
        "center": (0.502, 0.653),
        "axes": (0.145, 0.090),
        "fill": (0, 0, 0),
    },
}


def _resolve_params(condition: str, params: Mapping[str, Any] | None) -> dict[str, Any]:
    if condition not in CORRUPTIONS:
        raise ValueError(
            f"unknown corruption {condition!r}; expected one of {CORRUPTIONS}"
        )
    if condition == "original":
        return {}
    resolved = dict(DEFAULT_CORRUPTION_PARAMS[condition])
    if params:
        resolved.update(params)
    return resolved


def _apply_low_light(frame: np.ndarray, params: Mapping[str, Any]) -> np.ndarray:
    gamma = float(params["gamma"])
    clip = float(params["clahe_clip"])
    grid = int(params["clahe_grid"])
    normalized = frame.astype(np.float32) / 255.0
    darkened = np.clip(np.power(normalized, gamma) * 255.0, 0.0, 255.0).astype(np.uint8)
    lab = cv2.cvtColor(darkened, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    enhanced = clahe.apply(l_channel)
    return cv2.cvtColor(cv2.merge((enhanced, a_channel, b_channel)), cv2.COLOR_LAB2BGR)


def _apply_motion_blur(frame: np.ndarray, params: Mapping[str, Any]) -> np.ndarray:
    length = max(3, int(params["length"]))
    if length % 2 == 0:
        length += 1
    angle = float(params["angle"])
    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length // 2, :] = 1.0
    rotation = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rotation, (length, length))
    total = float(kernel.sum())
    if total > 0:
        kernel /= total
    return cv2.filter2D(frame, -1, kernel)


def _fill_ellipse(
    frame: np.ndarray,
    center: tuple[float, float],
    axes: tuple[float, float],
    fill: tuple[int, int, int],
) -> None:
    height, width = frame.shape[:2]
    cx = int(round(float(center[0]) * width))
    cy = int(round(float(center[1]) * height))
    ax = max(1, int(round(float(axes[0]) * width)))
    ay = max(1, int(round(float(axes[1]) * height)))
    cv2.ellipse(frame, (cx, cy), (ax, ay), 0, 0, 360, fill, thickness=-1)


def _apply_eye_occlusion(frame: np.ndarray, params: Mapping[str, Any]) -> np.ndarray:
    output = frame.copy()
    centers = tuple(tuple(center) for center in params["centers"])
    axes = tuple(params["axes"])
    fill = tuple(int(value) for value in params["fill"])
    for center in centers:
        _fill_ellipse(output, center, axes, fill)
    return output


def _apply_mouth_occlusion(frame: np.ndarray, params: Mapping[str, Any]) -> np.ndarray:
    output = frame.copy()
    center = tuple(params["center"])
    axes = tuple(params["axes"])
    fill = tuple(int(value) for value in params["fill"])
    _fill_ellipse(output, center, axes, fill)
    return output


def corrupt_frame(
    frame: np.ndarray,
    condition: str,
    *,
    params: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Corrupt one ``(H, W, 3)`` uint8 BGR frame.

    ``original`` returns the input unchanged; every other condition returns a
    new array.  The input is never mutated.
    """
    if condition == "original":
        _resolve_params(condition, params)
        return frame

    resolved = _resolve_params(condition, params)
    array = np.asarray(frame)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"expected an (H, W, 3) BGR frame, got shape {array.shape}")
    if array.dtype != np.uint8:
        raise TypeError(f"expected uint8 frames, got {array.dtype}")
    if condition == "low_light":
        return _apply_low_light(array, resolved)
    if condition == "motion_blur":
        return _apply_motion_blur(array, resolved)
    if condition == "eye_occlusion":
        return _apply_eye_occlusion(array, resolved)
    if condition == "mouth_occlusion":
        return _apply_mouth_occlusion(array, resolved)
    raise AssertionError(f"unhandled corruption {condition!r}")


def corrupt_frames(
    frames: np.ndarray,
    condition: str,
    *,
    params: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Apply a corruption to a ``(T, H, W, 3)`` uint8 BGR window.

    ``original`` is an identity (no copy).  Other conditions copy the window
    and corrupt every frame independently.
    """
    if condition == "original":
        _resolve_params(condition, params)
        return frames

    resolved = _resolve_params(condition, params)
    array = np.asarray(frames)
    if array.ndim != 4 or array.shape[-1] != 3:
        raise ValueError(
            f"expected a (T, H, W, 3) BGR window, got shape {array.shape}"
        )
    if array.dtype != np.uint8:
        raise TypeError(f"expected uint8 frames, got {array.dtype}")
    output = np.empty_like(array)
    for index in range(array.shape[0]):
        output[index] = corrupt_frame(array[index], condition, params=resolved)
    return output
