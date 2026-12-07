"""Build frozen MobileNetV3-Small feature caches for W14 corruption conditions.

The clean cache (``features/mobilenet_v3_small_16x576``) is untouched.  This
script reads the same accepted-window manifest and the same 160x160 aligned
``.npz`` frames, applies one deterministic corruption, and writes a separate
cache with the identical layout, so ``src/model/train.py`` and the RF baseline
can consume it without changes.

Corruptions (all applied on BGR uint8 frames, before RGB conversion):

* ``low_light``     : pixel values scaled by 0.35 (clipped),
* ``blur``          : Gaussian blur, 7x7, sigma 2.0,
* ``eye_occlusion`` : black band over the eye region (x 18-142, y 38-82),
* ``mouth_occlusion``: black band over the mouth region (x 52-118, y 92-132).

The eye/mouth boxes are fixed relative to the aligned 160x160 crop; the
alignment recipe is the frozen one from the clean pipeline, so the boxes are
deterministic and do not depend on a second landmark pass.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.common import load_config, sha256_file, write_json_atomic
from src.data.image_ops import bgr_to_rgb
from src.model.backbone import MobileNetV3FeatureExtractor
from src.model.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    _label_index,
    load_manifest,
    prior_columns,
)

CACHE_FILES = ("features.npy", "valid_mask.npy", "priors.npy", "index.csv", "meta.json")
CORRUPTIONS = (
    "low_light",
    "blur",
    "eye_occlusion",
    "mouth_occlusion",
    "eye_occlusion_rand",
    "mouth_occlusion_rand",
    "noise_block",
)


def _resolve_npz(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def _random_patch(rng: np.random.Generator, height: int, width: int) -> np.ndarray:
    """Return a random noise or solid-color BGR patch."""
    if rng.random() < 0.5:
        return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    color = rng.integers(0, 256, size=(1, 1, 3), dtype=np.uint8)
    return np.broadcast_to(color, (height, width, 3)).copy()


def _apply_random_block(
    frames: np.ndarray,
    rng: np.random.Generator,
    center_x: int,
    center_y: int,
    width_range: tuple[int, int],
    height_range: tuple[int, int],
) -> np.ndarray:
    """Paste a randomized occluder at a jittered location on a random frame subset."""
    out = frames.astype(np.float32).copy()
    height = int(rng.integers(height_range[0], height_range[1] + 1))
    width = int(rng.integers(width_range[0], width_range[1] + 1))
    cx = int(center_x + rng.integers(-12, 13))
    cy = int(center_y + rng.integers(-8, 9))
    x0 = int(np.clip(cx - width // 2, 0, 159 - width + 1))
    y0 = int(np.clip(cy - height // 2, 0, 159 - height + 1))
    x1, y1 = x0 + width, y0 + height
    patch = _random_patch(rng, height, width)
    alpha = float(rng.uniform(0.65, 1.0))
    apply_probability = float(rng.uniform(0.6, 1.0))
    for index in range(out.shape[0]):
        if rng.random() > apply_probability:
            continue
        frame_alpha = float(np.clip(alpha + rng.uniform(-0.1, 0.1), 0.5, 1.0))
        region = out[index, y0:y1, x0:x1]
        region *= 1.0 - frame_alpha
        region += frame_alpha * patch.astype(np.float32)
        out[index, y0:y1, x0:x1] = region
    return np.clip(out, 0, 255).astype(np.uint8)


def corrupt_frames(
    frames: np.ndarray,
    corruption: str,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply one corruption to a [T, H, W, 3] BGR uint8 window."""
    if corruption == "low_light":
        return np.clip(frames.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)
    if corruption == "blur":
        return np.stack([cv2.GaussianBlur(frame, (7, 7), 2.0) for frame in frames])
    if corruption == "eye_occlusion":
        out = frames.copy()
        out[:, 38:82, 18:142] = 0
        return out
    if corruption == "mouth_occlusion":
        out = frames.copy()
        out[:, 92:132, 52:118] = 0
        return out
    if corruption in {"eye_occlusion_rand", "mouth_occlusion_rand", "noise_block"}:
        rng = rng if rng is not None else np.random.default_rng()
        if corruption == "eye_occlusion_rand":
            return _apply_random_block(frames, rng, 80, 60, (80, 120), (24, 40))
        if corruption == "mouth_occlusion_rand":
            return _apply_random_block(frames, rng, 85, 112, (40, 70), (24, 40))
        return _apply_random_block(
            frames, rng, int(rng.integers(20, 141)), int(rng.integers(20, 141)),
            (30, 70), (30, 70),
        )
    raise ValueError(f"unknown corruption: {corruption!r}")


class CorruptedWindowDataset(Dataset):
    """Mirror of ``WindowDataset`` with one deterministic frame corruption."""

    def __init__(self, table: pd.DataFrame, corruption: str,
                 normalize_images: bool = True, frames_per_window: int = 16,
                 face_size: int = 160, seed: int = 20261204) -> None:
        self.table = table.reset_index(drop=True)
        self.corruption = corruption
        self.seed = int(seed)
        self.normalize_images = normalize_images
        self.frames_per_window = int(frames_per_window)
        self.face_size = int(face_size)
        self.prior_columns = tuple(prior_columns(table))

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, position: int):
        row = self.table.iloc[position]
        with np.load(_resolve_npz(row["npz_path"]), allow_pickle=False) as data:
            frames = np.asarray(data["frames"])
            valid_mask = np.asarray(data["valid_mask"])
        expected = (self.frames_per_window, self.face_size, self.face_size, 3)
        if frames.shape != expected:
            raise ValueError(f"{row['npz_path']}: expected {expected}, got {frames.shape}")
        rng = np.random.default_rng([self.seed, position])
        frames = corrupt_frames(frames, self.corruption, rng)
        rgb = bgr_to_rgb(frames)
        inputs = (
            torch.from_numpy(np.ascontiguousarray(rgb))
            .permute(0, 3, 1, 2)
            .contiguous()
            .float()
            .div_(255.0)
        )
        if self.normalize_images:
            inputs = (inputs - IMAGENET_MEAN) / IMAGENET_STD
        priors = row[list(self.prior_columns)].to_numpy(dtype=np.float32)
        label = _label_index(row["label"])
        return (inputs, torch.from_numpy(valid_mask.astype(bool, copy=False)),
                torch.from_numpy(priors), torch.tensor(label, dtype=torch.long),
                torch.tensor(int(position), dtype=torch.long))


def _select_windows(manifest: pd.DataFrame, limit: int) -> pd.DataFrame:
    if limit <= 0:
        return manifest
    groups = manifest.groupby(["split", "label"], sort=False, group_keys=False)
    per_group = max(1, limit // max(1, groups.ngroups))
    return groups.head(per_group)


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "features" / "windows.csv")
    parser.add_argument("--corruption", choices=CORRUPTIONS, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-windows", type=int, default=32)
    parser.add_argument("--frame-batch", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=20261204,
                        help="seed for randomized occluders; per-window rng = (seed, row)")
    parser.add_argument("--preview-dir", type=Path, default=None,
                        help="optional directory for a 4-frame QA strip per corruption")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    config = load_config()
    manifest = load_manifest(args.manifest)
    selected = _select_windows(manifest, args.limit)
    # Keep the original manifest row numbers before resetting for the cache.
    manifest_rows = selected.index.to_numpy(dtype=np.int64)
    selected = selected.copy().reset_index(drop=True)
    if selected.empty:
        raise SystemExit("no windows selected")

    output_dir = args.output_dir or (
        ROOT / "features" / f"mobilenet_v3_small_16x576_{args.corruption}"
    )
    existing = [output_dir / name for name in CACHE_FILES if (output_dir / name).exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"cache exists in {output_dir}; pass --overwrite to replace it")
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    backbone = MobileNetV3FeatureExtractor(
        pretrained=bool(config["model"]["pretrained"]), freeze=True
    ).to(device).eval()

    frames_per_window = int(config["preprocessing"]["frames_per_window"])
    face_size = int(config["preprocessing"]["face_size"])
    columns = prior_columns(selected)
    if len(columns) != int(config["model"]["prior_dim"]):
        raise SystemExit(
            f"manifest has {len(columns)} priors, config expects {config['model']['prior_dim']}"
        )

    dataset = CorruptedWindowDataset(selected, args.corruption,
                                     normalize_images=True,
                                     frames_per_window=frames_per_window,
                                     face_size=face_size,
                                     seed=args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_windows, shuffle=False,
                        num_workers=args.num_workers,
                        pin_memory=device.type == "cuda")

    total = len(dataset)
    features = np.empty((total, frames_per_window, backbone.feature_dim), dtype=np.float16)
    masks = np.empty((total, frames_per_window), dtype=bool)
    priors = np.empty((total, len(columns)), dtype=np.float32)
    written = 0
    progress = tqdm(loader, desc=f"{args.corruption} ({total})", unit="win")
    for inputs, valid_mask, prior, _label, _index in progress:
        batch_size = int(inputs.shape[0])
        frames = inputs.reshape(batch_size * frames_per_window, 3, face_size, face_size)
        chunks = []
        for start in range(0, frames.shape[0], args.frame_batch):
            chunk = frames[start:start + args.frame_batch].to(
                device, non_blocking=device.type == "cuda")
            with torch.inference_mode(), torch.autocast(
                device_type=device.type, dtype=torch.float16,
                enabled=device.type == "cuda"):
                chunks.append(backbone(chunk).to(torch.float16).cpu())
        encoded = torch.cat(chunks, dim=0).reshape(
            batch_size, frames_per_window, backbone.feature_dim)
        features[written:written + batch_size] = encoded.numpy()
        masks[written:written + batch_size] = np.asarray(valid_mask, dtype=bool)
        priors[written:written + batch_size] = np.asarray(prior, dtype=np.float32)
        written += batch_size
        progress.set_postfix(done=f"{written}/{total}")
    progress.close()
    if written != total:
        raise RuntimeError(f"wrote {written} windows, expected {total}")

    np.save(output_dir / "features.npy", features)
    np.save(output_dir / "valid_mask.npy", masks)
    np.save(output_dir / "priors.npy", priors)
    index = selected.copy()
    index.insert(0, "cache_row", np.arange(len(index), dtype=np.int64))
    index.insert(1, "manifest_row", manifest_rows)
    index.to_csv(output_dir / "index.csv", index=False)
    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "corruption": args.corruption,
        "corruption_definition": {
            "low_light": "BGR uint8 * 0.35, clipped",
            "blur": "GaussianBlur 7x7 sigma 2.0 per frame",
            "eye_occlusion": "black band y 38:82, x 18:142",
            "mouth_occlusion": "black band y 92:132, x 52:118",
            "eye_occlusion_rand": "randomized patch near eyes; jittered center/size/texture/alpha; 60-100% frames",
            "mouth_occlusion_rand": "randomized patch near mouth; jittered center/size/texture/alpha; 60-100% frames",
            "noise_block": "randomized patch anywhere in the 160x160 crop; control for any block",
        }[args.corruption],
        "corruption_seed": int(args.seed),
        "num_windows": int(total),
        "frames_per_window": frames_per_window,
        "face_size": face_size,
        "feature_dim": int(backbone.feature_dim),
        "dtype": "float16",
        "backbone": config["model"]["backbone"],
        "pretrained": bool(config["model"]["pretrained"]),
        "prior_columns": list(columns),
        "config_sha256": sha256_file(ROOT / "configs" / "default.yaml"),
        "manifest_sha256": sha256_file(args.manifest),
        "limit": int(args.limit),
        "image_normalization": {
            "mean": IMAGENET_MEAN.flatten().tolist(),
            "std": IMAGENET_STD.flatten().tolist(),
            "source": "ImageNet",
        },
    }
    write_json_atomic(output_dir / "meta.json", meta)

    if args.preview_dir is not None:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
        sample = selected.iloc[0]
        with np.load(_resolve_npz(sample["npz_path"])) as data:
            clean = np.asarray(data["frames"])
        strip = []
        for name in ("clean", args.corruption):
            frames = (
                clean if name == "clean"
                else corrupt_frames(clean, name, np.random.default_rng(args.seed))
            )
            row = np.concatenate([frames[i] for i in (0, 5, 10, 15)], axis=1)
            cv2.putText(row, name, (4, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 0), 1, cv2.LINE_AA)
            strip.append(row)
        preview_path = args.preview_dir / f"corruption_strip_{args.corruption}.png"
        ok, buffer = cv2.imencode(".png", np.concatenate(strip, axis=0))
        if not ok:
            raise RuntimeError(f"PNG encoding failed for {preview_path}")
        preview_path.write_bytes(buffer.tobytes())

    print(f"cache:    {output_dir}")
    print(f"windows:  {total}")
    print(f"features: {features.shape} {features.dtype}")
    print(f"device:   {device}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
