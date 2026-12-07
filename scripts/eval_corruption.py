"""Evaluate a trained W13 checkpoint on a clean or corrupted feature cache.

Training stays on the clean cache.  This script only runs inference, so the
same checkpoint can be scored under every W14 corruption condition.  It writes
one JSON per (checkpoint, cache) pair with window, video, and subject-bootstrap
metrics, plus a small summary CSV used by the W14 delta table.
"""

from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.common import read_json, write_json_atomic
from src.model.dataset import CachedFeatureDataset, PriorNormalizer
from src.model.factory import build_model
from src.model.train import CELLS, _evaluate_detailed, _make_loader


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--split-column", default="split")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--summary", type=Path,
                        default=ROOT / "experiments" / "w14" / "corruption_eval.csv")
    parser.add_argument("--label", default="",
                        help="corruption label; defaults to cache meta corruption")
    parser.add_argument("--bootstrap-n", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261105)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    device = _device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cell = checkpoint["cell"]
    temporal, use_prior = CELLS[cell]
    model_config = copy.deepcopy(checkpoint["model_config"])
    model = build_model(model_config, temporal=temporal, use_prior=use_prior)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    normalizer_state = checkpoint["normalizer"]
    normalizer = PriorNormalizer(
        tuple(normalizer_state["columns"]),
        np.asarray(normalizer_state["mean"], dtype=np.float32),
        np.asarray(normalizer_state["std"], dtype=np.float32),
    )
    dataset = CachedFeatureDataset(
        args.cache_dir, split=args.split, split_column=args.split_column,
        prior_normalizer=normalizer,
    )
    loader = _make_loader(dataset, args.batch_size, False,
                          int(checkpoint.get("seed", 20261105)),
                          args.num_workers, device)
    detailed = _evaluate_detailed(
        model, loader, use_prior, device, dataset.table,
        args.bootstrap_n, args.bootstrap_seed,
    )
    cache_meta = read_json(Path(args.cache_dir) / "meta.json")
    label = args.label or cache_meta.get("corruption", "clean")
    window = detailed["window"]
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "label": label,
        "checkpoint": str(args.checkpoint),
        "cache_dir": str(args.cache_dir),
        "cache_corruption": cache_meta.get("corruption", "clean"),
        "split": args.split,
        "split_column": args.split_column,
        "cell": cell,
        "seed": checkpoint.get("seed"),
        "metrics": detailed,
    }
    output = args.output or (
        ROOT / "experiments" / "w14" / "eval"
        / f"{args.checkpoint.stem}__{label}__{args.split}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output, result)

    row = {
        "checkpoint": str(args.checkpoint),
        "cell": cell,
        "seed": checkpoint.get("seed"),
        "label": label,
        "split": args.split,
        "window_macro_f1": window["macro_f1"],
        "window_balanced_accuracy": window["balanced_accuracy"],
        "window_qwk": window["quadratic_weighted_kappa"],
        "window_accuracy": window["accuracy"],
        "video_macro_f1_mean_prob": detailed["video"]["mean_prob"]["macro_f1"],
        "window_macro_f1_ci_low": detailed["bootstrap"]["window_macro_f1"]["low"],
        "window_macro_f1_ci_high": detailed["bootstrap"]["window_macro_f1"]["high"],
        "alert_recall": window["per_class_recall"].get("alert"),
        "low_vigilant_recall": window["per_class_recall"].get("low_vigilant"),
        "drowsy_recall": window["per_class_recall"].get("drowsy"),
        "result_json": str(output),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.summary) if args.summary.exists() else pd.DataFrame()
    frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
    # Re-running the same (checkpoint, label, split) must replace the old row,
    # not append a duplicate that would silently reweight the summary means.
    key = [column for column in ("checkpoint", "cell", "seed", "label", "split")
           if column in frame.columns]
    if key:
        frame = frame.drop_duplicates(subset=key, keep="last")
    frame.to_csv(args.summary, index=False)

    print(f"{cell} seed={checkpoint.get('seed')} {label:18s} "
          f"window F1={window['macro_f1']:.4f} "
          f"BA={window['balanced_accuracy']:.4f} "
          f"QWK={window['quadratic_weighted_kappa']:+.4f} "
          f"alert={window['per_class_recall'].get('alert', float('nan')):.3f}")
    print(f"json: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
