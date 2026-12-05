"""H2 mechanism probe: does the classifier rely more on priors when vision degrades?

The FiLM gate is a function of the prior vector only, so gate activation cannot
change when a corruption is applied to the visual branch alone.  This probe
therefore measures the *classifier's* reliance on priors instead: for every
prior-bearing checkpoint and corruption condition it evaluates the test split
twice, once with the real priors and once with priors replaced by the training
mean (zero after normalization).  The prior contribution is

    prior_delta = MacroF1(real priors) - MacroF1(zeroed priors)

A larger prior_delta under corruption is the operational version of H2.

Example
-------
    python scripts/probe_prior_reliance.py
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
from torch.utils.data import DataLoader, Dataset

from src.model.dataset import CachedFeatureDataset, PriorNormalizer, WindowSample
from src.model.factory import build_model
from src.model.train import _evaluate


CONDITIONS = (
    "original",
    "low_light",
    "motion_blur",
    "eye_occlusion",
    "mouth_occlusion",
)
PRIOR_CELLS = ("frame_prior", "gru_prior")
CLEAN_CACHE = ROOT / "features" / "mobilenet_v3_small_16x576"


class ZeroPriorDataset(Dataset):
    """Wrap a cache dataset and replace the priors with the train mean (zero)."""

    def __init__(self, base: Dataset) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, position: int) -> WindowSample:
        sample = self.base[position]
        return sample._replace(priors=torch.zeros_like(sample.priors))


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
        default=ROOT / "experiments" / "corruption" / "prior_reliance.csv",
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


def _metrics(
    checkpoint: dict,
    cache_dir: Path,
    zero_priors: bool,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    use_prior = bool(checkpoint["use_prior"])
    temporal = bool(checkpoint["temporal"])
    model = build_model(
        checkpoint["model_config"], temporal=temporal, use_prior=use_prior
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    dataset: Dataset = CachedFeatureDataset(
        cache_dir,
        split=args.split,
        split_column=args.split_column,
        prior_normalizer=_normalizer(checkpoint),
    )
    if zero_priors:
        dataset = ZeroPriorDataset(dataset)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    window = _evaluate(model, loader, use_prior, device)
    recall = window.get("per_class_recall", {})
    return {
        "macro_f1": float(window.get("macro_f1", float("nan"))),
        "accuracy": float(window.get("accuracy", float("nan"))),
        "qwk": float(window.get("quadratic_weighted_kappa", float("nan"))),
        "recall_alert": float(recall.get("alert", float("nan"))),
        "recall_drowsy": float(recall.get("drowsy", float("nan"))),
    }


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
            for mode, zero in (("real", False), ("zero", True)):
                metrics = _metrics(checkpoint, cache_dir, zero, args, device)
                rows.append(
                    {
                        "checkpoint": path.name,
                        "cell": checkpoint["cell"],
                        "seed": int(checkpoint["seed"]),
                        "condition": condition,
                        "prior_mode": mode,
                        **metrics,
                    }
                )
            print(
                f"{checkpoint['cell']:<12} seed {checkpoint['seed']} "
                f"{condition:<15} done"
            )

    frame = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)

    real = frame[frame.prior_mode == "real"].set_index(
        ["cell", "seed", "condition"]
    )[["macro_f1", "accuracy", "qwk"]]
    zero = frame[frame.prior_mode == "zero"].set_index(
        ["cell", "seed", "condition"]
    )[["macro_f1", "accuracy", "qwk"]]
    delta = real - zero
    delta = delta.rename(columns=lambda name: f"{name}_delta").reset_index()
    merged = frame.merge(delta, on=["cell", "seed", "condition"], how="left")
    merged.to_csv(args.output.with_name(args.output.stem + "_with_delta.csv"), index=False)

    summary = (
        delta.groupby(["cell", "condition"])
        .agg(
            n_seeds=("seed", "nunique"),
            prior_delta_mean=("macro_f1_delta", "mean"),
            prior_delta_sd=("macro_f1_delta", "std"),
            accuracy_delta_mean=("accuracy_delta", "mean"),
            qwk_delta_mean=("qwk_delta", "mean"),
        )
        .reset_index()
    )
    summary_path = args.output.with_name(args.output.stem + "_summary.csv")
    summary.to_csv(summary_path, index=False)

    print(f"\nwindows: {args.output}")
    print(f"summary: {summary_path}")
    print(
        summary.pivot(index="cell", columns="condition", values="prior_delta_mean")
        .reindex(columns=list(args.conditions))
        .round(4)
        .to_string()
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
