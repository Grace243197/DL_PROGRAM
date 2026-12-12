"""Probe the FiLM gate of prior-bearing cells under clean and corrupted input.

For every ``frame_prior`` / ``gru_prior`` checkpoint this script forwards the
subject-disjoint test windows through the model and records statistics of the
sigmoid gate ``g = sigma(MLP(priors))``:

* global gate mean / std (all window x channel values),
* per-window gate mean and its dispersion across windows,
* fraction of gate values above 0.5,
* gate mean on correctly vs incorrectly classified windows,
* gate mean per true class.

The clean condition is the reference; a systematic increase under corruption is
consistent with H2 (the gate relies more on priors when appearance degrades).

Example
-------
    python scripts/probe_gate.py --bootstrap-n 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.model.dataset import CachedFeatureDataset, PriorNormalizer
from src.model.factory import build_model


CONDITIONS = (
    "original",
    "low_light",
    "motion_blur",
    "eye_occlusion",
    "mouth_occlusion",
)
PRIOR_CELLS = ("frame_prior", "gru_prior")
CLEAN_CACHE = ROOT / "features" / "mobilenet_v3_small_16x576"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=ROOT / "experiments" / "main" / "checkpoints",
    )
    parser.add_argument("--clean-cache", type=Path, default=CLEAN_CACHE)
    parser.add_argument("--split", default="test")
    parser.add_argument("--split-column", default="split")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "experiments" / "corruption" / "gate_stats.csv",
    )
    return parser.parse_args()


def _cache_dir(clean_cache: Path, condition: str) -> Path:
    if condition == "original":
        return clean_cache
    return clean_cache.with_name(f"{clean_cache.name}_{condition}")


def _normalizer(checkpoint: dict) -> PriorNormalizer:
    state = checkpoint["normalizer"]
    return PriorNormalizer(
        tuple(state["columns"]),
        np.asarray(state["mean"], dtype=np.float32),
        np.asarray(state["std"], dtype=np.float32),
    )


@torch.inference_mode()
def _probe_one(
    checkpoint: dict,
    cache_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    use_prior = bool(checkpoint["use_prior"])
    temporal = bool(checkpoint["temporal"])
    if not use_prior:
        raise ValueError("gate probe requires a prior-bearing cell")
    model = build_model(
        checkpoint["model_config"], temporal=temporal, use_prior=use_prior
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    dataset = CachedFeatureDataset(
        cache_dir,
        split=args.split,
        split_column=args.split_column,
        prior_normalizer=_normalizer(checkpoint),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    gate_sum = 0.0
    gate_sq_sum = 0.0
    gate_count = 0
    gate_gt_half = 0
    window_means = []
    window_stds = []
    correct_sum = 0.0
    correct_count = 0
    incorrect_sum = 0.0
    incorrect_count = 0
    class_sum = {0: 0.0, 1: 0.0, 2: 0.0}
    class_count = {0: 0, 1: 0, 2: 0}

    for inputs, valid_mask, priors, labels, _index in loader:
        inputs = inputs.to(device, non_blocking=True)
        valid_mask = valid_mask.to(device, non_blocking=True)
        priors = priors.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        output = model(inputs, valid_mask, priors)
        gate = output.gate
        if gate is None:
            raise RuntimeError("model returned no gate")
        gate = gate.float()
        predictions = output.logits.argmax(dim=1)

        gate_sum += float(gate.sum().item())
        gate_sq_sum += float(gate.square().sum().item())
        gate_count += int(gate.numel())
        gate_gt_half += int((gate > 0.5).sum().item())
        means = gate.mean(dim=1)
        stds = gate.std(dim=1, unbiased=False)
        window_means.append(means.cpu().numpy())
        window_stds.append(stds.cpu().numpy())
        correct = predictions == labels
        if bool(correct.any()):
            correct_sum += float(means[correct].sum().item())
            correct_count += int(correct.sum().item())
        if bool((~correct).any()):
            incorrect_sum += float(means[~correct].sum().item())
            incorrect_count += int((~correct).sum().item())
        for class_index in (0, 1, 2):
            selected = labels == class_index
            if bool(selected.any()):
                class_sum[class_index] += float(means[selected].sum().item())
                class_count[class_index] += int(selected.sum().item())

    window_means_array = np.concatenate(window_means)
    window_stds_array = np.concatenate(window_stds)
    global_mean = gate_sum / gate_count
    global_std = float(np.sqrt(max(gate_sq_sum / gate_count - global_mean ** 2, 0.0)))
    result = {
        "n_windows": int(len(window_means_array)),
        "gate_mean": float(global_mean),
        "gate_std": global_std,
        "gate_frac_gt_half": float(gate_gt_half / gate_count),
        "window_gate_mean": float(window_means_array.mean()),
        "window_gate_sd": float(window_means_array.std()),
        "window_gate_std_mean": float(window_stds_array.mean()),
        "gate_correct": correct_sum / correct_count if correct_count else float("nan"),
        "gate_incorrect": incorrect_sum / incorrect_count if incorrect_count else float("nan"),
        "gate_alert": class_sum[0] / class_count[0] if class_count[0] else float("nan"),
        "gate_low_vigilant": class_sum[1] / class_count[1] if class_count[1] else float("nan"),
        "gate_drowsy": class_sum[2] / class_count[2] if class_count[2] else float("nan"),
    }
    return result


def main() -> int:
    args = _parse_args()
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    checkpoints = []
    for path in sorted(args.checkpoint_dir.glob("*.pt")):
        if not any(f"_{cell}_seed" in path.name for cell in PRIOR_CELLS):
            continue
        if args.seeds and int(path.stem.rsplit("seed", 1)[-1]) not in set(args.seeds):
            continue
        checkpoints.append(path)
    if not checkpoints:
        raise SystemExit(f"no prior-cell checkpoints found in {args.checkpoint_dir}")

    rows = []
    for path in checkpoints:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        for condition in args.conditions:
            cache_dir = _cache_dir(args.clean_cache, condition)
            if not (cache_dir / "meta.json").exists():
                raise SystemExit(f"missing cache: {cache_dir}")
            stats = _probe_one(checkpoint, cache_dir, args, device)
            rows.append(
                {
                    "checkpoint": path.name,
                    "cell": checkpoint["cell"],
                    "seed": int(checkpoint["seed"]),
                    "condition": condition,
                    "split": args.split,
                    **stats,
                }
            )
            print(
                f"{checkpoint['cell']:<12} seed {checkpoint['seed']} "
                f"{condition:<15} gate_mean {stats['gate_mean']:.4f} "
                f"std {stats['gate_std']:.4f}"
            )

    frame = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)

    summary = (
        frame.groupby(["cell", "condition"])
        .agg(
            n_seeds=("seed", "nunique"),
            gate_mean=("gate_mean", "mean"),
            gate_mean_sd=("gate_mean", "std"),
            gate_std=("gate_std", "mean"),
            gate_frac_gt_half=("gate_frac_gt_half", "mean"),
            window_gate_sd=("window_gate_sd", "mean"),
            gate_correct=("gate_correct", "mean"),
            gate_incorrect=("gate_incorrect", "mean"),
            gate_alert=("gate_alert", "mean"),
            gate_low_vigilant=("gate_low_vigilant", "mean"),
            gate_drowsy=("gate_drowsy", "mean"),
        )
        .reset_index()
    )
    summary_path = args.output.with_name(args.output.stem + "_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"\nwindows: {args.output}")
    print(f"summary: {summary_path}")
    print(
        summary.pivot(index="cell", columns="condition", values="gate_mean")
        .reindex(columns=list(args.conditions))
        .round(4)
        .to_string()
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
