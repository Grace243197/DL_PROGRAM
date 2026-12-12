"""Occlusion sensitivity for a trained checkpoint (W16).

For each test window, mask the eye region, the mouth region, and several
random single eye-size ellipses, then measure the drop in the predicted-class
probability.  Negative drops indicate an increase in probability. This historical design
uses unequal mask sizes. Use w16_cam.py for matched-area comparisons.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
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
EYE_CENTERS = ((0.356, 0.365), (0.645, 0.365))
EYE_AXES = (0.095, 0.055)
MOUTH_CENTER = (0.502, 0.653)
MOUTH_AXES = (0.145, 0.090)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--npz", type=Path, nargs="+", required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "features" / "windows.csv")
    parser.add_argument("--random-trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "experiments" / "w16" / "occlusion")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def _load(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    temporal, use_prior = CELLS[checkpoint["cell"]]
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
    backbone = MobileNetV3FeatureExtractor(pretrained=bool(checkpoint.get("model_config", {}).get("pretrained", True)), freeze=True).to(device).eval()
    return checkpoint, model, backbone, normalizer, use_prior, device


def _preprocess(frames: np.ndarray, device: torch.device) -> torch.Tensor:
    rgb = frames[..., ::-1]
    inputs = (
        torch.from_numpy(np.ascontiguousarray(rgb))
        .permute(0, 3, 1, 2).contiguous().float().div_(255.0)
    )
    return ((inputs - IMAGENET_MEAN) / IMAGENET_STD).to(device)


def _predict(frames, valid, priors, model, backbone, use_prior, device) -> np.ndarray:
    inputs = _preprocess(frames, device)
    with torch.inference_mode():
        features = backbone(inputs).unsqueeze(0)
        mask = torch.from_numpy(valid).unsqueeze(0).to(device)
        prior_t = torch.from_numpy(priors).to(device)
        logits = model(features, mask, prior_t if use_prior else None).logits
        return torch.softmax(logits.float(), dim=1)[0].cpu().numpy()


def _ellipse_mask(frames, centers, axes):
    out = frames.copy()
    height, width = out.shape[1:3]
    for index in range(out.shape[0]):
        for cx, cy in centers:
            cv2.ellipse(out[index], (int(cx * width), int(cy * height)),
                        (max(1, int(axes[0] * width)), max(1, int(axes[1] * height))),
                        0, 0, 360, (0, 0, 0), thickness=-1)
    return out


def _row(npz: Path, table: pd.DataFrame, normalizer, ax: str, delta: float,
         baseline: float, masked: float) -> dict:
    key = str(npz).replace("\\", "/")
    match = table[table["npz_path"].astype(str).str.replace("\\", "/") == key]
    row = match.iloc[0]
    return {"npz": str(npz), "subject_id": row["subject_id"],
            "class_name": row["class_name"], "mask": ax,
            "baseline_prob": baseline, "masked_prob": masked, "delta": delta}


def main() -> int:
    args = _parse_args()
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    checkpoint, model, backbone, normalizer, use_prior, device = _load(
        args.checkpoint, device)
    table = pd.read_csv(args.manifest, dtype={"subject_id": str})
    rng = np.random.default_rng(args.seed)
    rows = []
    for npz in args.npz:
        key = str(npz).replace("\\", "/")
        match = table[table["npz_path"].astype(str).str.replace("\\", "/") == key]
        if match.empty:
            raise SystemExit(f"{npz} is not in the manifest")
        row = match.iloc[0]
        priors = normalizer.transform(
            row[list(normalizer.columns)].to_numpy(dtype=np.float32)[None, :])
        with np.load(npz, allow_pickle=False) as data:
            frames = np.asarray(data["frames"])
            valid = np.asarray(data["valid_mask"], dtype=bool)
        baseline_probs = _predict(frames, valid, priors, model, backbone, use_prior, device)
        target = int(baseline_probs.argmax())
        baseline = float(baseline_probs[target])
        masks = {
            "eye": _ellipse_mask(frames, EYE_CENTERS, EYE_AXES),
            "mouth": _ellipse_mask(frames, [MOUTH_CENTER], MOUTH_AXES),
        }
        for trial in range(args.random_trials):
            cx, cy = rng.uniform(0.2, 0.8, size=2)
            masks[f"random_{trial}"] = _ellipse_mask(
                frames, [(cx, cy)], EYE_AXES)
        for name, masked_frames in masks.items():
            probs = _predict(masked_frames, valid, priors, model, backbone,
                             use_prior, device)
            masked = float(probs[target])
            rows.append(_row(npz, table, normalizer, name,
                             baseline - masked, baseline, masked))
        print(f"{npz.name}: true={row['class_name']} pred={CLASS_NAMES[target]} "
              f"base={baseline:.3f}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "occlusion_sensitivity.csv", index=False)
    summary = (frame.groupby("mask")
               .agg(n=("delta", "size"), delta_mean=("delta", "mean"),
                    delta_sd=("delta", "std"))
               .reset_index())
    summary.to_csv(args.output_dir / "occlusion_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print(f"csv: {args.output_dir / 'occlusion_sensitivity.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
