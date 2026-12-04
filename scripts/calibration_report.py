"""Calibration report for a CNN checkpoint or the RF-Prior joblib (W16-style).

Computes accuracy, mean confidence, expected calibration error (ECE, 10 bins),
multiclass Brier score, and negative log-likelihood on a held-out split.
The W15 error analysis found CNN top errors at confidence ~1.0; this script
quantifies that overconfidence instead of only reporting Macro-F1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model.dataset import CachedFeatureDataset, PriorNormalizer
from src.model.factory import build_model
from src.model.train import CELLS, _make_loader

LABEL_TO_INDEX = {0: 0, 5: 1, 10: 2}
METADATA_COLUMNS = {
    "source_file", "video_key", "subject_id", "split", "label", "class_name",
    "window_index", "start_s", "end_s", "npz_path",
    "within_split", "subject_split", "cache_row", "manifest_row",
}


def _ece(confidence: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(confidence)
    value = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence >= low) & (confidence < high if high < 1.0 else confidence <= high)
        if not mask.any():
            continue
        value += mask.sum() / total * abs(correct[mask].mean() - confidence[mask].mean())
    return float(value)


def _metrics(probabilities: np.ndarray, labels: np.ndarray) -> dict:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    onehot = np.zeros_like(probabilities)
    onehot[np.arange(len(labels)), labels] = 1.0
    true_prob = np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1.0)
    return {
        "n": int(len(labels)),
        "accuracy": float((predictions == labels).mean()),
        "mean_confidence": float(confidence.mean()),
        "ece_10bin": _ece(confidence, (predictions == labels).astype(float)),
        "brier": float(((probabilities - onehot) ** 2).sum(axis=1).mean()),
        "nll": float(-np.log(true_prob).mean()),
    }


def _cnn_predictions(args) -> tuple[np.ndarray, np.ndarray, dict]:
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cell = checkpoint["cell"]
    temporal, use_prior = CELLS[cell]
    model = build_model(checkpoint["model_config"],
                        temporal=temporal, use_prior=use_prior)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    state = checkpoint["normalizer"]
    normalizer = PriorNormalizer(
        tuple(state["columns"]),
        np.asarray(state["mean"], dtype=np.float32),
        np.asarray(state["std"], dtype=np.float32),
    )
    dataset = CachedFeatureDataset(
        args.cache_dir, split=args.split, split_column=args.split_column,
        prior_normalizer=normalizer,
    )
    loader = _make_loader(dataset, 128, False, int(checkpoint.get("seed", 0)),
                          0, device)
    probabilities, targets = [], []
    with torch.inference_mode():
        for batch in loader:
            inputs, valid_mask, priors, labels, _index = batch
            logits = model(
                inputs.to(device), valid_mask.to(device),
                priors.to(device) if use_prior else None,
            ).logits.float()
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
            targets.append(labels.numpy())
    return np.concatenate(probabilities), np.concatenate(targets), {
        "cell": cell, "seed": checkpoint.get("seed"), "checkpoint": str(args.checkpoint)
    }


def _rf_predictions(args) -> tuple[np.ndarray, np.ndarray, dict]:
    bundle = joblib.load(args.joblib)
    model = bundle["model"]
    features = list(bundle["features"])
    table = pd.read_csv(args.manifest, dtype={"subject_id": str})
    table["subject_id"] = table["subject_id"].astype(str).str.zfill(2)
    subset = table.loc[table[args.split_column].astype(str) == args.split]
    probabilities = model.predict_proba(subset[features])
    classes = np.asarray(model.named_steps["randomforestclassifier"].classes_)
    order = [int(np.flatnonzero(classes == value)[0]) for value in (0, 5, 10)]
    probabilities = probabilities[:, order]
    labels = np.asarray([LABEL_TO_INDEX[int(v)] for v in subset["label"]])
    return probabilities, labels, {"cell": "rf_prior", "seed": None,
                                   "checkpoint": str(args.joblib)}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--joblib", type=Path)
    parser.add_argument("--cache-dir", type=Path,
                        default=ROOT / "features" / "mobilenet_v3_small_16x576")
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "features" / "windows.csv")
    parser.add_argument("--split-column", default="split")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "experiments" / "w16" / "calibration")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.checkpoint is not None:
        probabilities, labels, meta = _cnn_predictions(args)
    else:
        probabilities, labels, meta = _rf_predictions(args)
    result = {**meta, **(_metrics(probabilities, labels))}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{meta['cell']}_seed{meta['seed']}" if meta.get("seed") is not None else meta["cell"]
    path = args.output_dir / f"{tag}_{args.split}.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"json: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
