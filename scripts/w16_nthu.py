"""Prepare an authorized participant-indexed NTHU-DDD release for the W16 probes.

The manifest assigns subjects and explicitly names *drowsiness* annotations.
No activity, folder or filename is used to infer a drowsiness label.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

if __package__:
    from . import w16_models as w
    from .w16_binary import DEFAULT_CACHE, require, validate_index
else:
    import w16_models as w
    from w16_binary import DEFAULT_CACHE, require, validate_index

from src.data.common import load_config
from src.data.facial_features import FaceExtractor, summarize_priors

COLUMNS = ("subject_id", "video_key", "split", "scenario", "video", "annotation")
DEFAULT = w.ROOT / "data/nthu/manifest.csv"


def labels_from_text(text):
    """Accept one binary digit per frame. '?' marks a frame without a verified label."""
    seq = re.sub(r"[\s,]+", "", text.strip("\ufeff"))
    require(bool(seq) and set(seq) <= set("01?"), "need per-frame 0/1/? drowsiness labels")
    return np.fromiter((int(v) if v != "?" else -1 for v in seq), dtype=np.int8)


def window_label(values):
    if len(values) == 0 or not np.isin(values, [0, 1]).all():
        return None
    margin = 2 * int(np.sum(values)) - len(values)
    return None if margin == 0 else int(margin > 0)


def check_manifest(frame):
    require(set(COLUMNS) <= set(frame.columns), f"manifest must have {COLUMNS}")
    frame = frame.loc[:, list(COLUMNS)].copy()
    for col in COLUMNS:
        frame[col] = frame[col].str.strip()
        require(frame[col].notna().all() and not frame[col].eq("").any(), f"blank {col}")
    for col in ["video_key", "video", "annotation"]:
        require(frame[col].str.casefold().is_unique, "duplicate " + col)
    frame["subject_id"] = frame.subject_id.map(lambda s: str(int(s)) if s.isdecimal() else s.casefold())
    validate_index(frame.assign(window_index=0))
    require(frame.loc[frame.split.eq("test"), "subject_id"].nunique() >= 2, "need multiple test subjects")
    return frame.sort_values(["split", "subject_id", "video_key"])


def inventory(manifest):
    if not manifest.is_file():
        raise FileNotFoundError("No NTHU manifest. See reports/w16/NTHU.md for required inputs.")
    frame = check_manifest(pd.read_csv(manifest, dtype=str, keep_default_na=False))
    base = manifest.parent.resolve()
    seen = set()
    for row in frame.itertuples(index=False):
        for field in ("video", "annotation"):
            path = (base / getattr(row, field)).resolve()
            require(path.is_relative_to(base) and path.is_file(), f"missing/outside inventory: {path.name}")
            require(path not in seen, "reused source or labels")
            seen.add(path)
        labels = labels_from_text((base / row.annotation).read_text(encoding="utf-8-sig"))
        cap = cv2.VideoCapture(str(base / row.video))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            require(cap.isOpened() and np.isfinite(fps) and fps > 0 and n >= round(5 * fps) >= 16,
                    f"{row.video_key}: unreadable or short video")
            require(n == len(labels), f"{row.video_key}: {n} frames, {len(labels)} labels")
        finally:
            cap.release()
    return frame


def windows(row, base, detector, settings, audit):
    labels = labels_from_text((base / row.annotation).read_text(encoding="utf-8-sig"))
    cap = cv2.VideoCapture(str(base / row.video))
    detector.last_box = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        size = int(round(fps * settings["window_seconds"]))
        for idx in range(len(labels) // size):
            start = idx * size
            label = window_label(labels[start:start + size])
            positions = set(np.linspace(0, size - 1, 16, dtype=int))
            items = []
            for f in range(size):
                require(cap.grab(), f"{row.video_key}: frame {start + f} missing")
                if f in positions and label is not None:
                    ok, frame = cap.retrieve()
                    require(ok and frame is not None, f"{row.video_key}: decode error")
                    items.append(detector.extract(frame))
            info = dict(subject_id=row.subject_id, split=row.split, video_key=row.video_key,
                        scenario=row.scenario, window_index=idx, label=label)
            if label is None:
                audit.append(dict(**info, status="unknown_or_tied"))
                continue
            mask = np.asarray([item.detected for item in items], bool)
            if mask.mean() < .9:
                audit.append(dict(**info, status="face_qc", valid=int(mask.sum())))
                continue
            audit.append(dict(**info, status="accepted", valid=int(mask.sum())))
            values = summarize_priors(np.stack([item.prior for item in items]), mask, settings)
            yield {**info, **values}, np.stack([item.crop for item in items]), mask
    finally:
        cap.release()


def prepare(manifest, frame, output, device):
    require(not output.exists() or not any(output.iterdir()), "use a fresh output directory")
    settings = load_config()["preprocessing"]
    require((settings["window_seconds"], settings["frames_per_window"], settings["face_size"]) ==
            (5, 16, 160), "expected the frozen 5 s / 16 frames / 160 px settings")
    cols = json.loads((DEFAULT_CACHE / "meta.json").read_text(encoding="utf-8"))["prior_columns"]
    output.mkdir(parents=True, exist_ok=True)
    split = {part: sorted(group.subject_id.unique()) for part, group in frame.groupby("split")}
    split["manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    (output / "nthu_subject_split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    encoder = w.backbone(device)
    records, features, masks, audit = [], [], [], []
    with FaceExtractor(settings) as detector, torch.inference_mode():
        for row in frame.itertuples(index=False):
            for info, frames, mask in windows(row, manifest.parent, detector, settings, audit):
                inputs, _, _ = w.tensors(frames, mask, None, None, settings, False, device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    feat = encoder(inputs)
                features.append(feat.half().cpu().numpy())
                masks.append(mask)
                records.append(dict(cache_row=len(records), **info))
            print(row.video_key, "accepted so far", len(records), flush=True)
    pd.DataFrame(audit).to_csv(output / "qc.csv", index=False, lineterminator="\n")
    require(bool(records), "no usable labeled windows")
    index = pd.DataFrame(records)
    validate_index(index)
    for part, sub in index.groupby("split"):
        require(set(sub.label) == {0, 1}, f"{part}: missing class after QC")
        require(set(sub.subject_id) == set(split[part]), f"{part}: participant lost to QC")
    index.to_csv(output / "index.csv", index=False, lineterminator="\n")
    np.save(output / "features.npy", np.stack(features))
    np.save(output / "valid_mask.npy", np.stack(masks))
    np.save(output / "priors.npy", index[cols].to_numpy(dtype=np.float32))
    meta = dict(dataset="NTHU-DDD", prior_columns=cols, device=str(device),
                label_rule="majority of all frames, exclude ties and unknowns",
                backbone="mobilenet_v3_small", **split)
    (output / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT)
    ap.add_argument("--cache", type=Path, default=w.ROOT / "features/nthu_w16")
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    try:
        data = inventory(args.manifest)
    except (FileNotFoundError, ValueError) as exc:
        ap.error(str(exc))
    print(data.groupby("split").agg({"subject_id": "nunique", "video_key": "size"}))
    if not args.validate_only:
        prepare(args.manifest, data, args.cache, torch.device(args.device))


if __name__ == "__main__":
    main()
