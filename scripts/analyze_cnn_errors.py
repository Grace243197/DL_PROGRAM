"""Per-subject error analysis for a trained CNN checkpoint (W15).

Mirrors ``scripts/analyze_rf_errors.py`` but reads cached features and exports
the model's window predictions, per-subject error rates, and contact sheets for
the main confusion pairs.  Intended for the W14 checkpoints so the RF and CNN
failure modes can be compared on the same test windows.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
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

CLASS_NAMES = {0: "alert", 1: "low_vigilant", 2: "drowsy"}
LABEL_TO_INDEX = {0: 0, 5: 1, 10: 2}
KEY_FEATURES = [
    "ear_mean", "ear_min", "mar_mean", "mar_max",
    "pitch_mean", "yaw_mean", "roll_mean",
    "ecr_sampled", "blink_events_sampled", "yawn_events_sampled",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path,
                        default=ROOT / "features" / "mobilenet_v3_small_16x576")
    parser.add_argument("--split-column", default="split")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "experiments" / "w15" / "cnn_errors")
    parser.add_argument("--figure-dir", type=Path,
                        default=ROOT / "reports" / "error_cases_cnn")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _contact_sheet(rows: pd.DataFrame, path: Path, title: str) -> None:
    tiles = []
    for _, row in rows.iterrows():
        with np.load(ROOT / row["npz_path"], allow_pickle=False) as data:
            frames = np.asarray(data["frames"])
        strip = np.concatenate([frames[i] for i in (0, 5, 10, 15)], axis=1)
        cv2.putText(
            strip,
            f"{row['true_name']}->{row['pred_name']} p={row['confidence']:.2f} s{row['subject_id']}",
            (4, 154), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1, cv2.LINE_AA,
        )
        tiles.append(strip)
    if not tiles:
        return
    sheet = np.concatenate(tiles, axis=0)
    cv2.putText(sheet, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 255), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(".png", sheet)
    if not ok:
        raise RuntimeError(f"PNG encoding failed for {path}")
    path.write_bytes(buffer.tobytes())


def main() -> int:
    args = _parse_args()
    device = _device(args.device)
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
    probabilities, predictions, targets = [], [], []
    with torch.inference_mode():
        for batch in loader:
            inputs, valid_mask, priors, labels, _index = batch
            logits = model(
                inputs.to(device), valid_mask.to(device),
                priors.to(device) if use_prior else None,
            ).logits.float()
            probabilities.append(torch.softmax(logits, dim=1).cpu())
            predictions.append(logits.argmax(dim=1).cpu())
            targets.append(labels.cpu())
    probabilities = torch.cat(probabilities).numpy()
    predictions = torch.cat(predictions).numpy()
    targets = torch.cat(targets).numpy()

    table = dataset.table.reset_index(drop=True)
    if len(table) != len(targets):
        raise RuntimeError(f"table has {len(table)} rows, predictions {len(targets)}")
    inverse = {v: k for k, v in LABEL_TO_INDEX.items()}
    true_labels = np.asarray([inverse[int(v)] for v in targets])
    pred_labels = np.asarray([inverse[int(v)] for v in predictions])

    result = table.copy()
    result["true_name"] = [CLASS_NAMES[LABEL_TO_INDEX[int(v)]] for v in true_labels]
    result["pred_name"] = [CLASS_NAMES[int(v)] for v in predictions]
    result["confidence"] = probabilities.max(axis=1)
    result["p_alert"] = probabilities[:, 0]
    result["p_low"] = probabilities[:, 1]
    result["p_drowsy"] = probabilities[:, 2]
    result["correct"] = predictions == targets
    columns = [
        "subject_id", "video_key", "split", "true_name", "pred_name",
        "confidence", "p_alert", "p_low", "p_drowsy", "correct",
        *KEY_FEATURES, "npz_path",
    ]
    result = result[columns]
    errors = result.loc[~result["correct"]].sort_values("confidence", ascending=False)

    tag = f"{cell}_seed{checkpoint.get('seed')}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    errors.to_csv(args.output_dir / f"{tag}_errors.csv", index=False)
    pairs = Counter(f"{t}->{p}" for t, p in zip(errors["true_name"], errors["pred_name"]))
    by_subject = Counter(errors["subject_id"])
    summary = {
        "checkpoint": str(args.checkpoint),
        "cell": cell,
        "seed": checkpoint.get("seed"),
        "label": args.cache_dir.name,
        "n_test_windows": int(len(result)),
        "n_correct": int(result["correct"].sum()),
        "n_errors": int(len(errors)),
        "accuracy": float(result["correct"].mean()),
        "errors_by_pair": dict(sorted(pairs.items(), key=lambda kv: -kv[1])),
        "errors_by_subject": dict(sorted(by_subject.items(), key=lambda kv: -kv[1])),
        "top_error_confidence_mean": float(errors["confidence"].head(50).mean()),
    }
    with (args.output_dir / f"{tag}_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    for pair, count in pairs.most_common(5):
        subset = errors.loc[
            (errors["true_name"] + "->" + errors["pred_name"]) == pair
        ].head(args.top_k)
        safe = pair.replace("->", "_to_")
        _contact_sheet(subset, args.figure_dir / f"{tag}_{safe}.png",
                       f"{tag} {pair} (n={count})")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"csv: {args.output_dir / f'{tag}_errors.csv'}")
    print(f"figures: {args.figure_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
