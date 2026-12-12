"""Grad-CAM for a trained checkpoint on one accepted window (W16).

The frozen MobileNetV3-Small feature map is the CAM target.  The trained head
(frame pooling or GRU) is used to score the predicted class; gradients flow
back to the last convolutional feature map.  Output is a 4-frame contact
sheet with the heatmap overlaid.

This is a qualitative diagnostic, not a segmentation method.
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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--npz", type=Path, nargs="+", required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "features" / "windows.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "gradcam")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def _load(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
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
    backbone = MobileNetV3FeatureExtractor(pretrained=bool(checkpoint.get("model_config", {}).get("pretrained", True)), freeze=True).to(device).eval()
    return checkpoint, model, backbone, normalizer, use_prior, device


def _window(path: Path, table: pd.DataFrame, normalizer, device):
    key = str(path).replace("\\", "/")
    matches = table[table["npz_path"].astype(str).str.replace("\\", "/") == key]
    if matches.empty:
        raise SystemExit(f"{path} is not in the manifest")
    row = matches.iloc[0]
    priors = row[list(normalizer.columns)].to_numpy(dtype=np.float32)
    priors = normalizer.transform(priors[None, :])
    with np.load(path, allow_pickle=False) as data:
        frames = np.asarray(data["frames"])
        valid = np.asarray(data["valid_mask"], dtype=bool)
    rgb = frames[..., ::-1]
    images = (
        torch.from_numpy(np.ascontiguousarray(rgb))
        .permute(0, 3, 1, 2).contiguous().float().div_(255.0)
    )
    images = (images - IMAGENET_MEAN) / IMAGENET_STD
    return frames, valid, priors, images.to(device), row


def _gradcam(model, backbone, images, valid, priors, use_prior, device):
    was_training = model.training
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.eval()
    images = images.requires_grad_(True)
    spatial = backbone.features(images)
    spatial.retain_grad()
    pooled = backbone.pool(spatial).flatten(1).unsqueeze(0)
    mask = torch.from_numpy(valid).unsqueeze(0).to(device)
    priors_t = torch.from_numpy(priors).to(device)
    logits = model(pooled, mask, priors_t if use_prior else None).logits
    probabilities = torch.softmax(logits.float(), dim=1)[0].detach().cpu().numpy()
    target = int(probabilities.argmax())
    model.zero_grad(set_to_none=True)
    logits[0, target].backward()
    gradients = spatial.grad
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * spatial).sum(dim=1))
    cam = cam - cam.amin(dim=(1, 2), keepdim=True)
    cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
    model.train(was_training)
    return cam.detach().cpu().numpy(), probabilities, target


def _overlay(frame: np.ndarray, cam: np.ndarray) -> np.ndarray:
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    return cv2.addWeighted(frame, 0.55, heat, 0.45, 0)


def main() -> int:
    args = _parse_args()
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    checkpoint, model, backbone, normalizer, use_prior, device = _load(
        args.checkpoint, device)
    table = pd.read_csv(args.manifest, dtype={"subject_id": str})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in args.npz:
        frames, valid, priors, images, row = _window(Path(path), table, normalizer, device)
        cam, probabilities, target = _gradcam(
            model, backbone, images, valid, priors, use_prior, device)
        tiles = []
        for index in (0, 5, 10, 15):
            resized = cv2.resize(cam[index], (frames.shape[2], frames.shape[1]))
            tile = _overlay(frames[index], resized)
            cv2.putText(tile, f"{CLASS_NAMES[target]} {probabilities[target]:.2f} f{index}",
                        (4, 154), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1)
            tiles.append(tile)
        sheet = np.concatenate(tiles, axis=1)
        name = f"{row['subject_id']}_{row['video_key']}_w{int(row['window_index']):06d}"
        output = args.output_dir / f"{name}.png"
        ok, buffer = cv2.imencode(".png", sheet)
        if not ok:
            raise RuntimeError(f"PNG encoding failed for {output}")
        output.write_bytes(buffer.tobytes())
        print(f"{name}: true={row['class_name']} "
              f"pred={CLASS_NAMES[target]} p={probabilities[target]:.3f} -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
