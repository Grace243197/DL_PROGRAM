"""Probe the FiLM gate of a trained prior-injection checkpoint.

The mechanism probe asks what the prior gate does: its mean, spread, saturation,
and whether it differs by class or subject.  This first version runs on a clean
split; the corruption conditions from W14 can call the same collector later.

Example:

    python scripts/probe_gate.py \
      --checkpoint experiments/within/checkpoints/<run>.pt \
      --cache-dir features/mobilenet_v3_small_16x576_within \
      --split test \
      --output experiments/within/gate_probe.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model.dataset import CachedFeatureDataset, PriorNormalizer
from src.model.factory import build_model


def _load_checkpoint(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # older torch without weights_only
        return torch.load(path, map_location="cpu")


def _normalizer_from_checkpoint(state: dict) -> PriorNormalizer:
    return PriorNormalizer(
        columns=tuple(state["columns"]),
        mean=np.asarray(state["mean"], dtype=np.float32),
        std=np.asarray(state["std"], dtype=np.float32),
    )


def collect(
    checkpoint_path: Path,
    cache_dir: Path,
    split: str,
    split_column: str,
    batch_size: int,
    max_batches: int,
    device: torch.device,
) -> dict:
    checkpoint = _load_checkpoint(checkpoint_path)
    if not checkpoint.get("use_prior"):
        raise SystemExit("checkpoint has use_prior=False; there is no FiLM gate")
    model = build_model(
        checkpoint["model_config"],
        temporal=bool(checkpoint["temporal"]),
        use_prior=True,
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    dataset = CachedFeatureDataset(
        cache_dir, split=split, split_column=split_column,
        prior_normalizer=_normalizer_from_checkpoint(checkpoint["normalizer"]),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    table = dataset.table.reset_index(drop=True)

    all_gate = []
    all_labels = []
    all_subjects = []
    seen = 0
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            if max_batches and batch_index >= max_batches:
                break
            inputs, valid_mask, priors, labels, manifest_rows = batch
            output = model(
                inputs.to(device),
                valid_mask.to(device),
                priors.to(device),
            )
            if output.gate is None:
                raise SystemExit("model returned no gate")
            count = int(labels.numel())
            all_gate.append(output.gate.detach().cpu().float().numpy())
            all_labels.append(labels.numpy())
            all_subjects.append(table.loc[seen:seen + count - 1, "subject_id"].to_numpy())
            seen += count

    gate = np.concatenate(all_gate)
    labels = np.concatenate(all_labels)
    subjects = np.concatenate(all_subjects)
    if len(gate) != len(table):
        # max_batches was used; keep the matching prefix
        table = table.iloc[: len(gate)]

    class_names = {0: "alert", 1: "low_vigilant", 2: "drowsy"}
    per_class = {}
    for value, name in class_names.items():
        mask = labels == value
        if mask.any():
            per_class[name] = {
                "n": int(mask.sum()),
                "gate_mean": float(gate[mask].mean()),
                "gate_std": float(gate[mask].std()),
                "per_dim_mean": gate[mask].mean(axis=0).round(6).tolist(),
            }
    per_subject = {}
    for subject in np.unique(subjects):
        mask = subjects == subject
        per_subject[str(subject)] = {
            "n": int(mask.sum()),
            "gate_mean": float(gate[mask].mean()),
            "gate_std": float(gate[mask].std()),
        }
    return {
        "checkpoint": str(checkpoint_path),
        "run_id": checkpoint.get("run_id"),
        "cell": checkpoint.get("cell"),
        "split": split,
        "split_column": split_column,
        "n_windows": int(len(gate)),
        "gate_dim": int(gate.shape[1]),
        "gate_mean": float(gate.mean()),
        "gate_std": float(gate.std()),
        "gate_min": float(gate.min()),
        "gate_max": float(gate.max()),
        "saturated_low_fraction": float((gate < 0.01).mean()),
        "saturated_high_fraction": float((gate > 0.99).mean()),
        "per_dim_mean": gate.mean(axis=0).round(6).tolist(),
        "per_dim_std": gate.std(axis=0).round(6).tolist(),
        "per_class": per_class,
        "per_subject": per_subject,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--cache-dir", type=Path,
        default=ROOT / "features" / "mobilenet_v3_small_16x576_within",
    )
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--split-column", default="within_split")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    result = collect(
        checkpoint_path=args.checkpoint,
        cache_dir=args.cache_dir,
        split=args.split,
        split_column=args.split_column,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
        device=device,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        print(f"Wrote {args.output}")
    print(json.dumps({k: result[k] for k in (
        "run_id", "cell", "split", "n_windows", "gate_dim",
        "gate_mean", "gate_std", "saturated_low_fraction",
        "saturated_high_fraction", "per_class",
    )}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
