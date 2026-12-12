"""Minimal single-window demo for a trained checkpoint.

Usage:
    python demo/predict_window.py \
      --checkpoint experiments/w14/clean/checkpoints/<run>.pt \
      --npz data/windows/test/01/0/<video>/w000000.npz

The npz must be one of the accepted windows in features/windows.csv so the
34 priors and valid_mask can be read.  This is a research prototype, not a
medical or driving-safety product.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model.backbone import MobileNetV3FeatureExtractor
from src.model.dataset import IMAGENET_MEAN, IMAGENET_STD, PriorNormalizer
from src.model.factory import build_model
from src.model.train import CELLS

CLASS_NAMES = ("alert", "low_vigilant", "drowsy")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "features" / "windows.csv")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cell = checkpoint["cell"]
    temporal, use_prior = CELLS[cell]
    model = build_model(checkpoint["model_config"],
                        temporal=temporal, use_prior=use_prior)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    backbone = MobileNetV3FeatureExtractor(pretrained=bool(checkpoint.get("model_config", {}).get("pretrained", True)), freeze=True).to(device).eval()

    state = checkpoint["normalizer"]
    normalizer = PriorNormalizer(
        tuple(state["columns"]),
        np.asarray(state["mean"], dtype=np.float32),
        np.asarray(state["std"], dtype=np.float32),
    )
    table = pd.read_csv(args.manifest, dtype={"subject_id": str})
    key = str(args.npz).replace("\\", "/")
    matches = table[table["npz_path"].astype(str).str.replace("\\", "/") == key]
    if matches.empty:
        raise SystemExit(f"{args.npz} is not in {args.manifest}")
    row = matches.iloc[0]
    priors = row[list(normalizer.columns)].to_numpy(dtype=np.float32)
    priors = normalizer.transform(priors[None, :])

    with np.load(args.npz, allow_pickle=False) as data:
        frames = np.asarray(data["frames"])
        valid_mask = np.asarray(data["valid_mask"], dtype=bool)
    rgb = frames[..., ::-1]  # BGR -> RGB
    inputs = (
        torch.from_numpy(np.ascontiguousarray(rgb))
        .permute(0, 3, 1, 2)
        .contiguous()
        .float()
        .div_(255.0)
    )
    inputs = ((inputs - IMAGENET_MEAN) / IMAGENET_STD).to(device)
    mask = torch.from_numpy(valid_mask).unsqueeze(0).to(device)
    prior_t = torch.from_numpy(priors).to(device)

    with torch.inference_mode():
        frame_features = backbone(inputs).unsqueeze(0)  # (1, T, 576)
        logits = model(frame_features, mask, prior_t if use_prior else None).logits
        probabilities = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()

    print(f"checkpoint: {args.checkpoint}")
    print(f"cell:       {cell}")
    print(f"window:     {row['subject_id']} / {row['video_key']} / {row['npz_path']}")
    print(f"top-1:      {CLASS_NAMES[int(probabilities.argmax())]} "
          f"({probabilities.max():.3f})")
    for name, probability in zip(CLASS_NAMES, probabilities):
        print(f"  {name:13s} {probability:.4f}")
    print("NOTE: research prototype; not for medical or driving-safety use.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
