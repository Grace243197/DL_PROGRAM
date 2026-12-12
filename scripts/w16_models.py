"""Shared evaluation helpers for the official W13 subject-disjoint checkpoints."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.facial_features import summarize_priors
from src.model.backbone import MobileNetV3FeatureExtractor
from src.model.dataset import IMAGENET_MEAN, IMAGENET_STD, PriorNormalizer
from src.model.factory import build_model
from src.model.train import CELLS

DEFAULT = ROOT / "experiments/main/checkpoints"
TABLES = ROOT / "reports/w16/tables"
LABELS = ("alert", "low_vigilant", "drowsy")


def samples(manifest, per_video=1):
    df = pd.read_csv(manifest, dtype={"subject_id": str})
    test = df[df.split.eq("test")].sort_values(["subject_id", "label", "video_key", "window_index"])
    if not test.npz_path.is_unique or test.video_key.nunique() != 27 or test.subject_id.nunique() != 9:
        raise ValueError("expected the 27 held-out videos from nine subjects")
    selected = test.groupby("video_key", sort=False).head(per_video)
    if len(selected) != 27 * per_video:
        raise ValueError("missing test examples")
    return selected.reset_index(drop=True)


def head(directory, cell, seed, device):
    paths = list(directory.glob(f"*_{cell}_seed{seed}.pt"))
    if len(paths) != 1:
        raise ValueError(f"expected exactly one {cell} seed {seed} checkpoint")
    path = paths[0]
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["cell"] != cell or state["seed"] != seed or state.get("fold") is not None:
        raise ValueError("checkpoint identity mismatch")
    temporal, prior = CELLS[cell]
    model = build_model(state["model_config"], temporal=temporal, use_prior=prior)
    model.load_state_dict(state["model_state"], strict=True)
    norm = state["normalizer"]
    normalizer = PriorNormalizer(tuple(norm["columns"]), np.array(norm["mean"], np.float32),
                                 np.array(norm["std"], np.float32))
    ident = {"checkpoint": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return model.to(device).eval(), normalizer, state["model_config"]["preprocessing"], ident


def backbone(device):
    return MobileNetV3FeatureExtractor(pretrained=True, freeze=True).to(device).eval()


def read_window(path):
    with np.load(path, allow_pickle=False) as raw:
        frames, mask, prior = raw["frames"], raw["valid_mask"].astype(bool), raw["priors"]
    if frames.shape != (16, 160, 160, 3) or mask.shape != (16,) or prior.shape != (16, 5):
        raise ValueError(f"bad window shape in {path}")
    return frames, mask, prior


def tensors(frames, mask, prior, normalizer, settings, use_prior, device):
    images = torch.from_numpy(np.ascontiguousarray(frames[..., ::-1]))
    images = images.permute(0, 3, 1, 2).contiguous().float().div_(255.)
    images = ((images - IMAGENET_MEAN) / IMAGENET_STD).to(device)
    m = torch.from_numpy(mask).unsqueeze(0).to(device)
    z = None
    if use_prior:
        values = summarize_priors(prior, mask, settings)
        vec = np.asarray([[values[k] for k in normalizer.columns]], dtype=np.float32)
        z = torch.from_numpy(normalizer.transform(vec)).to(device)
    return images, m, z


def predict(model, encoder, batch):
    images, mask, z = batch
    return model(encoder(images).unsqueeze(0), mask, z).logits.softmax(-1)[0]
