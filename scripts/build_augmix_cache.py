"""Assemble a matched-augmentation training cache from the W14 condition caches.

The backbone is frozen, so training-time visual augmentation has to be
materialised as features before training.  This script creates one cache whose
``train`` rows are drawn from the per-condition caches according to a seeded
mixing scheme, while ``val`` and ``test`` rows keep the clean features.  The
priors, valid masks, and index are copied from the clean cache unchanged.

Example
-------
    python scripts/build_augmix_cache.py --mix uniform5 --seed 20261105

The resulting cache is written next to the clean cache as
``mobilenet_v3_small_16x576_augmix_uniform5`` and is gitignored.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.data.augmix import assign_conditions, resolve_mix
from src.data.common import read_json, sha256_file, write_json_atomic
from src.data.corruptions import CORRUPTIONS


CLEAN_CACHE = ROOT / "features" / "mobilenet_v3_small_16x576"
CHUNK_ROWS = 512


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-cache", type=Path, default=CLEAN_CACHE)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="destination cache (default: <clean-cache>_augmix_<mix>)",
    )
    parser.add_argument(
        "--mix",
        default="uniform5",
        help="preset name or explicit name=weight list, e.g. original=0.5,low_light=0.5",
    )
    parser.add_argument("--seed", type=int, default=20261105)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _condition_cache(clean_cache: Path, condition: str) -> Path:
    if condition == "original":
        return clean_cache
    return clean_cache.with_name(f"{clean_cache.name}_{condition}")


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return None


def _check_alignment(clean_cache: Path, conditions: list[str]) -> None:
    """Verify every condition cache shares the clean index, masks, and priors."""
    index = pd.read_csv(clean_cache / "index.csv", dtype={"subject_id": str})
    priors = np.load(clean_cache / "priors.npy", mmap_mode="r")
    masks = np.load(clean_cache / "valid_mask.npy", mmap_mode="r")
    clean_features = np.load(clean_cache / "features.npy", mmap_mode="r")
    for condition in conditions:
        if condition == "original":
            continue
        cache = _condition_cache(clean_cache, condition)
        meta = read_json(cache / "meta.json")
        if meta.get("corruption") != condition:
            raise SystemExit(
                f"{cache}: meta corruption={meta.get('corruption')!r}, expected {condition!r}"
            )
        if meta.get("corruption_impl") != "src.data.corruptions":
            raise SystemExit(
                f"{cache}: legacy or unversioned corruption cache; regenerate it with "
                f"scripts/extract_features.py --corruption {condition}"
            )
        other = pd.read_csv(cache / "index.csv", dtype={"subject_id": str})
        if not index.equals(other):
            raise SystemExit(f"{cache}: index.csv differs from the clean cache")
        if not np.array_equal(priors, np.load(cache / "priors.npy", mmap_mode="r")):
            raise SystemExit(f"{cache}: priors differ from the clean cache")
        if not np.array_equal(masks, np.load(cache / "valid_mask.npy", mmap_mode="r")):
            raise SystemExit(f"{cache}: valid_mask differs from the clean cache")
        features = np.load(cache / "features.npy", mmap_mode="r")
        if features.shape != clean_features.shape or features.dtype != clean_features.dtype:
            raise SystemExit(
                f"{cache}: features {features.shape}/{features.dtype} do not match "
                f"{clean_features.shape}/{clean_features.dtype}"
            )


def train_counts(index: pd.DataFrame, assignment: np.ndarray) -> dict:
    # Validation and test rows are always original, outside the training mix.
    return pd.Series(assignment[index["split"].eq("train").to_numpy()]).value_counts().to_dict()


def main() -> int:
    args = _parse_args()
    mix = resolve_mix(args.mix)
    clean_cache = Path(args.clean_cache)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else clean_cache.with_name(f"{clean_cache.name}_augmix_{args.mix}")
    )
    conditions = [name for name in CORRUPTIONS if name in mix]
    missing = [
        _condition_cache(clean_cache, name)
        for name in conditions
        if not (_condition_cache(clean_cache, name) / "meta.json").exists()
    ]
    if missing:
        raise SystemExit("missing condition cache: " + ", ".join(map(str, missing)))
    if output_dir.exists() and any(output_dir.glob("*")) and not args.overwrite:
        raise SystemExit(f"{output_dir} is not empty; pass --overwrite")

    print(f"checking cache alignment ({len(conditions)} conditions)")
    _check_alignment(clean_cache, conditions)

    index = pd.read_csv(clean_cache / "index.csv", dtype={"subject_id": str})
    if "split" not in index.columns:
        raise SystemExit("clean cache index has no 'split' column")
    assignment = assign_conditions(index["split"].tolist(), mix, args.seed)
    counts = train_counts(index, assignment)
    print("assigned train conditions:")
    for name in conditions:
        print(f"  {name:<16} {counts.get(name, 0):>6}")

    clean_features = np.load(clean_cache / "features.npy", mmap_mode="r")
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = np.lib.format.open_memmap(
        output_dir / "features.npy",
        mode="w+",
        dtype=clean_features.dtype,
        shape=clean_features.shape,
    )
    for condition in conditions:
        rows = np.flatnonzero(assignment == condition)
        if rows.size == 0:
            continue
        source = np.load(
            _condition_cache(clean_cache, condition) / "features.npy", mmap_mode="r"
        )
        for start in range(0, rows.size, CHUNK_ROWS):
            chunk = rows[start:start + CHUNK_ROWS]
            destination[chunk] = source[chunk]
        print(f"copied {rows.size} rows from {condition}")
    if "original" not in conditions:
        rows = np.flatnonzero(assignment == "original")
        for start in range(0, rows.size, CHUNK_ROWS):
            chunk = rows[start:start + CHUNK_ROWS]
            destination[chunk] = clean_features[chunk]
        print(f"copied {rows.size} clean rows (original not in mix)")
    destination.flush()
    del destination

    shutil.copyfile(clean_cache / "valid_mask.npy", output_dir / "valid_mask.npy")
    shutil.copyfile(clean_cache / "priors.npy", output_dir / "priors.npy")
    shutil.copyfile(clean_cache / "index.csv", output_dir / "index.csv")
    pd.DataFrame(
        {
            "cache_row": np.arange(len(index), dtype=np.int64),
            "split": index["split"].astype(str),
            "condition": assignment,
        }
    ).to_csv(output_dir / "assignment.csv", index=False)

    clean_meta = read_json(clean_cache / "meta.json")
    meta = {
        **clean_meta,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "corruption": f"augmix_{args.mix}",
        "corruption_params": {},
        "priors_source": "clean manifest (visual corruption only)",
        "augmentation": {
            "scheme": args.mix,
            "mix": mix,
            "assignment_file": "assignment.csv",
            "seed": int(args.seed),
            "train_only": True,
            "val_test": "original",
            "source_caches": {
                name: str(_condition_cache(clean_cache, name))
                for name in conditions
            },
            "train_condition_counts": {
                name: int(counts.get(name, 0)) for name in conditions
            },
            "clean_cache": str(clean_cache),
            "config_sha256": sha256_file(ROOT / "configs" / "default.yaml"),
        },
    }
    write_json_atomic(output_dir / "meta.json", meta)

    print(f"cache:   {output_dir}")
    print(f"windows: {len(index)} (train augmented; val/test clean)")
    print(f"features {clean_features.shape} {clean_features.dtype}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
