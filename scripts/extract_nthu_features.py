"""Extract frozen MobileNetV3 features for every NTHU-DDD frame.

The Kaggle mirrors store labelled frames (not videos), so this script works
at frame granularity: face crop 160x160 via the same ``FaceExtractor`` used
for UTA-RLDD, then one 576-d ImageNet feature per frame.

Outputs (under ``--output-dir``):
    features.npy  (N, 576) float16
    priors.npy    (N, 5)  float32  [ear, mar, pitch, yaw, roll]
    valid.npy     (N,)    bool
    index.csv     path, subject, label, scenario, frame, detected
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.data.common import load_config, write_json_atomic
from src.data.facial_features import FaceExtractor
from src.model.backbone import MobileNetV3FeatureExtractor
from src.model.dataset import IMAGENET_MEAN, IMAGENET_STD

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SUBJECT = re.compile(r"^(\d{2,3})(?:_|$)")
DROWSY_NAMES = {"drowsy", "sleepy", "sleepycombination", "yawning"}
ALERT_NAMES = {"notdrowsy", "non_drowsy", "nondrowsy", "alert", "awake", "not_drowsy"}


def parse_label(path: Path) -> int | None:
    parts = [part.lower() for part in path.parts]
    for part in reversed(parts[:-1]):
        if part in DROWSY_NAMES:
            return 1
        if part in ALERT_NAMES:
            return 0
    stem = path.stem.lower()
    if stem.endswith("_drowsy") or "sleepy" in stem:
        return 1
    if stem.endswith("_notdrowsy") or stem.endswith("_nondrowsy") or stem.endswith("_alert"):
        return 0
    return None


def parse_name(path: Path) -> tuple[str, str, int] | None:
    match = SUBJECT.match(path.stem)
    if not match:
        return None
    subject = match.group(1)
    tokens = path.stem.split("_")
    frame = None
    for token in reversed(tokens):
        if token.isdigit() and len(token) >= 3:
            frame = int(token)
            break
    if frame is None:
        return None
    scenario = "_".join(token for token in tokens[1:] if not token.isdigit())
    return subject, scenario, frame


def collect(root: Path, limit: int) -> pd.DataFrame:
    rows = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
            continue
        label = parse_label(path)
        parsed = parse_name(path)
        if label is None or parsed is None:
            continue
        subject, scenario, frame = parsed
        rows.append({"path": path.relative_to(root).as_posix(), "subject": subject,
                     "label": label, "scenario": scenario, "frame": frame})
    table = pd.DataFrame(rows)
    if table.empty:
        raise SystemExit(f"no labelled frames under {root}")
    table = table.sort_values(["subject", "label", "scenario", "frame"]).reset_index(drop=True)
    if limit > 0:
        table = (table.groupby(["subject", "label"], group_keys=False)
                 .head(max(1, limit // max(1, table.groupby(["subject", "label"]).ngroups)))
                 .reset_index(drop=True))
    return table


def to_tensor(crops: list[np.ndarray], face_size: int) -> torch.Tensor:
    batch = np.stack([cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) for crop in crops])
    tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).float().div_(255.0)
    tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
    return tensor


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path,
                        default=ROOT / "data" / "external" / "nthu_ddd" / "suyashpokle2__nthu-ddd")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "features" / "nthu_ddd")
    parser.add_argument("--limit", type=int, default=0, help="pilot subset size; 0 = all frames")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output = args.output_dir
    if (output / "features.npy").exists() and not args.overwrite:
        raise SystemExit(f"cache exists in {output}; pass --overwrite")
    output.mkdir(parents=True, exist_ok=True)

    config = load_config()
    settings = dict(config["preprocessing"])
    settings["face_detection_fallback"] = False
    face_size = int(settings["face_size"])

    table = collect(args.root, args.limit)
    print(f"frames: {len(table)}  subjects: {table['subject'].nunique()}  "
          f"classes: {table['label'].value_counts().to_dict()}", flush=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    pretrained = bool(config["model"]["pretrained"])
    backbone = MobileNetV3FeatureExtractor(pretrained=pretrained, freeze=True)
    backbone.to(device).eval()

    features = np.empty((len(table), backbone.feature_dim), dtype=np.float16)
    priors = np.full((len(table), 5), np.nan, dtype=np.float32)
    valid = np.zeros(len(table), dtype=bool)
    detected = np.zeros(len(table), dtype=bool)

    with FaceExtractor(settings) as extractor:
        for start in tqdm(range(0, len(table), args.batch_size), unit="batch"):
            batch = table.iloc[start:start + args.batch_size]
            crops, batch_priors, batch_valid = [], [], []
            for relative in batch["path"]:
                image = cv2.imread(str(args.root / relative))
                if image is None:
                    crops.append(np.zeros((face_size, face_size, 3), dtype=np.uint8))
                    batch_priors.append(np.full(5, np.nan, dtype=np.float32))
                    batch_valid.append(False)
                    continue
                result = extractor.extract(image)
                crops.append(result.crop)
                batch_priors.append(result.prior)
                batch_valid.append(result.detected)
            inputs = to_tensor(crops, face_size).to(device)
            with torch.inference_mode(), torch.autocast(device_type=device.type,
                                                        dtype=torch.float16,
                                                        enabled=device.type == "cuda"):
                encoded = backbone(inputs)
            end = start + len(batch)
            features[start:end] = encoded.float().cpu().numpy().astype(np.float16)
            priors[start:end] = np.stack(batch_priors).astype(np.float32)
            valid[start:end] = np.asarray(batch_valid, dtype=bool)
            detected[start:end] = np.asarray(batch_valid, dtype=bool)

    table["detected"] = detected
    np.save(output / "features.npy", features)
    np.save(output / "priors.npy", priors)
    np.save(output / "valid.npy", valid)
    table.to_csv(output / "index.csv", index=False)
    write_json_atomic(output / "meta.json", {
        "root": str(args.root),
        "frames": int(len(table)),
        "subjects": int(table["subject"].nunique()),
        "class_counts": {str(k): int(v) for k, v in table["label"].value_counts().items()},
        "detection_failure_rate": float(1 - valid.mean()),
        "feature_dim": int(backbone.feature_dim),
        "face_size": face_size,
        "pretrained": pretrained,
        "limit": int(args.limit),
    })
    print(f"cache: {output}")
    print(f"detection failure: {1 - valid.mean():.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
