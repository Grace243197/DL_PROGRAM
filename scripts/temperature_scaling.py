"""Temperature scaling for the four CNN cells (W16).

Fits one temperature per checkpoint on the validation split by minimizing
negative log-likelihood, then reports test ECE/Brier/NLL before and after.
Accuracy is unchanged by temperature scaling.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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


def _ece(confidence: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(confidence)
    value = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence >= low) & (confidence < high if high < 1.0 else confidence <= high)
        if mask.any():
            value += mask.sum() / total * abs(correct[mask].mean() - confidence[mask].mean())
    return float(value)


def _metrics(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> dict:
    scaled = logits / temperature
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    probabilities = np.exp(scaled) / np.exp(scaled).sum(axis=1, keepdims=True)
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correct = (predictions == labels).astype(float)
    onehot = np.zeros_like(probabilities)
    onehot[np.arange(len(labels)), labels] = 1.0
    true_prob = np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1.0)
    return {
        "accuracy": float(correct.mean()),
        "mean_confidence": float(confidence.mean()),
        "ece": _ece(confidence, correct),
        "brier": float(((probabilities - onehot) ** 2).sum(axis=1).mean()),
        "nll": float(-np.log(true_prob).mean()),
    }


def _collect(checkpoint_path: Path, cache_dir: Path, split: str,
             split_column: str, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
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
        cache_dir, split=split, split_column=split_column,
        prior_normalizer=normalizer,
    )
    loader = _make_loader(dataset, 128, False, int(checkpoint.get("seed", 0)), 0, device)
    logits, labels = [], []
    with torch.inference_mode():
        for batch in loader:
            inputs, valid_mask, priors, targets, _index = batch
            output = model(inputs.to(device), valid_mask.to(device),
                           priors.to(device) if use_prior else None).logits
            logits.append(output.float().cpu().numpy())
            labels.append(targets.numpy())
    logits = np.concatenate(logits)
    labels = np.concatenate(labels)
    labels = np.asarray(labels, dtype=np.int64)
    return checkpoint["cell"], checkpoint.get("seed"), logits, labels


def _fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    for temperature in np.linspace(0.5, 50.0, 991):
        nll = _metrics(logits, labels, temperature)["nll"]
        if nll < best_nll:
            best_t, best_nll = float(temperature), nll
    return best_t


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=ROOT / "experiments" / "w14" / "clean" / "checkpoints")
    parser.add_argument("--cache-dir", type=Path,
                        default=ROOT / "features" / "mobilenet_v3_small_16x576")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "experiments" / "w16" / "temperature")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    rows = []
    for checkpoint_path in sorted(args.checkpoint_dir.glob("*.pt")):
        cell, seed, val_logits, val_labels = _collect(
            checkpoint_path, args.cache_dir, "val", "split", device)
        _, _, test_logits, test_labels = _collect(
            checkpoint_path, args.cache_dir, "test", "split", device)
        temperature = _fit_temperature(val_logits, val_labels)
        before = _metrics(test_logits, test_labels, 1.0)
        after = _metrics(test_logits, test_labels, temperature)
        row = {
            "cell": cell,
            "seed": seed,
            "temperature": temperature,
            "accuracy": before["accuracy"],
            "ece_before": before["ece"],
            "ece_after": after["ece"],
            "brier_before": before["brier"],
            "brier_after": after["brier"],
            "nll_before": before["nll"],
            "nll_after": after["nll"],
            "mean_confidence_before": before["mean_confidence"],
            "mean_confidence_after": after["mean_confidence"],
        }
        rows.append(row)
        print(f"{cell} seed={seed} T={temperature:.2f} "
              f"ECE {before['ece']:.3f}->{after['ece']:.3f} "
              f"Brier {before['brier']:.3f}->{after['brier']:.3f}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "temperature_summary.csv", index=False)
    with (args.output_dir / "temperature_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    summary = frame.groupby("cell").agg(
        n=("seed", "size"),
        temperature=("temperature", "mean"),
        ece_before=("ece_before", "mean"),
        ece_after=("ece_after", "mean"),
        brier_before=("brier_before", "mean"),
        brier_after=("brier_after", "mean"),
    )
    summary.to_csv(args.output_dir / "temperature_by_cell.csv")
    print(summary.round(4).to_string())
    print(f"csv: {args.output_dir / 'temperature_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
