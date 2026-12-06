"""Evaluate trained checkpoints on the W14 corrupted test caches.

The visual features are recomputed from corrupted 160x160 crops, while the
34-d priors come from the clean manifest (the corruption is confined to the
visual branch).  Each checkpoint is evaluated on the clean cache and on every
corrupted cache, and paired seed-level differences against the clean condition
are summarised.

Example
-------
    python scripts/evaluate_corruption.py --bootstrap-n 1000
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
from src.model.metrics import DEFAULT_CLASS_NAMES
from src.model.train import _evaluate_detailed


CONDITIONS = (
    "original",
    "low_light",
    "motion_blur",
    "eye_occlusion",
    "mouth_occlusion",
)
CLEAN_CACHE = ROOT / "features" / "mobilenet_v3_small_16x576"
DEFAULT_CHECKPOINT_DIR = ROOT / "experiments" / "main" / "checkpoints"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--clean-cache", type=Path, default=CLEAN_CACHE)
    parser.add_argument("--split", default="test")
    parser.add_argument("--split-column", default="split")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--cells", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--bootstrap-n", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261105)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "experiments" / "corruption" / "eval_main_clean_models.csv",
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


def _load_checkpoint(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def _evaluate_one(
    checkpoint: dict,
    cache_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict, list[list[int]]]:
    temporal = bool(checkpoint["temporal"])
    use_prior = bool(checkpoint["use_prior"])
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
    detailed = _evaluate_detailed(
        model,
        loader,
        use_prior,
        device,
        dataset.table,
        args.bootstrap_n,
        args.bootstrap_seed,
    )
    window = detailed["window"]
    video = detailed.get("video", {})
    bootstrap = detailed.get("bootstrap", {})
    window_ci = bootstrap.get("window_macro_f1", {})
    recall = window.get("per_class_recall", {})
    mean_prob = video.get("mean_prob", {})
    majority = video.get("majority", {})
    confusion = window.get("confusion_matrix", [[0, 0, 0]] * 3)
    matrix = np.asarray(confusion, dtype=np.float64)
    predicted = matrix.sum(axis=0) / max(float(matrix.sum()), 1.0)
    return {
        "macro_f1": float(window.get("macro_f1", float("nan"))),
        "accuracy": float(window.get("accuracy", float("nan"))),
        "qwk": float(window.get("quadratic_weighted_kappa", float("nan"))),
        "recall_alert": float(recall.get("alert", float("nan"))),
        "recall_low_vigilant": float(recall.get("low_vigilant", float("nan"))),
        "recall_drowsy": float(recall.get("drowsy", float("nan"))),
        "pred_alert": float(predicted[0]),
        "pred_low_vigilant": float(predicted[1]),
        "pred_drowsy": float(predicted[2]),
        "video_mean_prob": float(mean_prob.get("macro_f1", float("nan"))),
        "video_majority": float(majority.get("macro_f1", float("nan"))),
        "ci_low": float(window_ci.get("low", float("nan"))),
        "ci_high": float(window_ci.get("high", float("nan"))),
        "n_windows": int(len(dataset)),
    }, confusion


def _summarize(frame: pd.DataFrame) -> pd.DataFrame:
    original = frame.loc[frame["condition"] == "original", ["cell", "seed", "macro_f1"]]
    original = original.rename(columns={"macro_f1": "macro_f1_clean"})
    paired = frame.merge(original, on=["cell", "seed"], how="left")
    paired["delta_macro_f1"] = paired["macro_f1"] - paired["macro_f1_clean"]
    rows = []
    for (cell, condition), group in paired.groupby(["cell", "condition"]):
        rows.append(
            {
                "cell": cell,
                "condition": condition,
                "n_seeds": int(group["seed"].nunique()),
                "macro_f1_mean": float(group["macro_f1"].mean()),
                "macro_f1_sd": float(group["macro_f1"].std(ddof=1)),
                "delta_mean": float(group["delta_macro_f1"].mean()),
                "delta_sd": float(group["delta_macro_f1"].std(ddof=1)),
                "recall_alert_mean": float(group["recall_alert"].mean()),
                "recall_drowsy_mean": float(group["recall_drowsy"].mean()),
                "qwk_mean": float(group["qwk"].mean()),
                "video_mean_prob_mean": float(group["video_mean_prob"].mean()),
            }
        )
    summary = pd.DataFrame(rows)
    summary = summary.sort_values(["cell", "condition"]).reset_index(drop=True)
    return summary


def main() -> int:
    args = _parse_args()
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    checkpoints = sorted(args.checkpoint_dir.glob("*.pt"))
    if args.cells:
        checkpoints = [
            p for p in checkpoints if any(f"_{cell}_seed" in p.name for cell in args.cells)
        ]
    if args.seeds:
        seeds = {int(seed) for seed in args.seeds}
        checkpoints = [
            p for p in checkpoints if int(p.stem.rsplit("seed", 1)[-1]) in seeds
        ]
    if not checkpoints:
        raise SystemExit(f"no checkpoints found in {args.checkpoint_dir}")

    rows = []
    confusion_rows = []
    for checkpoint_path in checkpoints:
        checkpoint = _load_checkpoint(checkpoint_path)
        for condition in args.conditions:
            cache_dir = _cache_dir(args.clean_cache, condition)
            if not (cache_dir / "meta.json").exists():
                raise SystemExit(f"missing cache: {cache_dir}")
            metrics, confusion = _evaluate_one(checkpoint, cache_dir, args, device)
            rows.append(
                {
                    "checkpoint": checkpoint_path.name,
                    "cell": checkpoint["cell"],
                    "seed": int(checkpoint["seed"]),
                    "condition": condition,
                    "split": args.split,
                    "cache_dir": str(cache_dir),
                    **metrics,
                }
            )
            for true_index, true_name in enumerate(DEFAULT_CLASS_NAMES):
                for pred_index, pred_name in enumerate(DEFAULT_CLASS_NAMES):
                    confusion_rows.append(
                        {
                            "checkpoint": checkpoint_path.name,
                            "cell": checkpoint["cell"],
                            "seed": int(checkpoint["seed"]),
                            "condition": condition,
                            "true_class": true_name,
                            "pred_class": pred_name,
                            "count": int(confusion[true_index][pred_index]),
                        }
                    )
            print(
                f"{checkpoint['cell']:<14} seed {checkpoint['seed']} "
                f"{condition:<15} macro-F1 {metrics['macro_f1']:.4f}"
            )

    frame = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    summary = _summarize(frame)
    summary_path = args.output.with_name(args.output.stem + "_summary.csv")
    summary.to_csv(summary_path, index=False)
    confusion_path = args.output.with_name(args.output.stem + "_confusion.csv")
    pd.DataFrame(confusion_rows).to_csv(confusion_path, index=False)

    print(f"\nwindows: {args.output}")
    print(f"summary: {summary_path}")
    print(f"confusion: {confusion_path}")
    print(
        summary.pivot(index="cell", columns="condition", values="delta_mean")
        .reindex(columns=list(args.conditions))
        .round(4)
        .to_string()
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
