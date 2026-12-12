"""Real-time webcam / video demo for a trained checkpoint.

Pipeline: OpenCV frame -> MediaPipe FaceMesh -> aligned 160x160 crop ->
16 samples over a 5-s window -> 34 priors -> frozen MobileNetV3 features ->
trained head -> class probabilities.

Examples:
    python demo/realtime_demo.py --checkpoint <ckpt> --camera 0
    python demo/realtime_demo.py --checkpoint <ckpt> --video sample.mp4 --no-display

RESEARCH PROTOTYPE.  Not a medical device or a driving-safety product.
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.facial_features import PRIOR_NAMES, FaceExtractor, summarize_priors
from src.model.backbone import MobileNetV3FeatureExtractor
from src.model.dataset import IMAGENET_MEAN, IMAGENET_STD, PriorNormalizer
from src.model.factory import build_model
from src.model.train import CELLS

CLASS_NAMES = ("alert", "low_vigilant", "drowsy")
PRIOR_ORDER = ["detection_failure_rate"]
for _name in PRIOR_NAMES:
    PRIOR_ORDER += [f"{_name}_valid_ratio", f"{_name}_mean", f"{_name}_std",
                    f"{_name}_min", f"{_name}_max", f"{_name}_trend_per_s"]
PRIOR_ORDER += ["ecr_sampled", "blink_events_sampled", "yawn_events_sampled"]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--window-seconds", type=float, default=5.0)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--face-size", type=int, default=160)
    parser.add_argument("--face-margin", type=float, default=0.20)
    parser.add_argument("--ear-closed", type=float, default=0.20)
    parser.add_argument("--mar-yawn", type=float, default=0.60)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def _load_checkpoint(path: Path, device: torch.device):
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
    if tuple(PRIOR_ORDER) != normalizer.columns:
        raise SystemExit("prior order mismatch with checkpoint normalizer")
    backbone = MobileNetV3FeatureExtractor(pretrained=bool(checkpoint.get("model_config", {}).get("pretrained", True)), freeze=True).to(device).eval()
    return checkpoint, model, backbone, normalizer, use_prior, device


def _predict(crops, priors, valid, settings, model, backbone, normalizer,
             use_prior, device):
    summary = summarize_priors(np.asarray(priors), np.asarray(valid), settings)
    if not any(valid):
        return np.zeros(3, dtype=np.float32), summary
    vector = np.asarray([summary[name] for name in PRIOR_ORDER], dtype=np.float32)
    vector = normalizer.transform(vector[None, :])
    rgb = np.asarray(crops)[..., ::-1]  # BGR -> RGB
    inputs = (
        torch.from_numpy(np.ascontiguousarray(rgb))
        .permute(0, 3, 1, 2).contiguous().float().div_(255.0)
    )
    inputs = ((inputs - IMAGENET_MEAN) / IMAGENET_STD).to(device)
    priors_t = torch.from_numpy(vector).to(device)
    with torch.inference_mode():
        features = backbone(inputs).unsqueeze(0)
        mask = torch.tensor(valid, dtype=torch.bool, device=device).unsqueeze(0)
        logits = model(features, mask, priors_t if use_prior else None).logits
        probabilities = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
    return probabilities, summary


def _draw(frame, probabilities, summary, collected, target):
    display = frame.copy()
    has_prediction = float(np.max(probabilities)) > 0
    if has_prediction:
        for index, (name, probability) in enumerate(zip(CLASS_NAMES, probabilities)):
            cv2.putText(display, f"{name}: {probability:.2f}", (10, 30 + 28 * index),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0) if index == int(probabilities.argmax()) else (255, 255, 255),
                        2)
        cv2.putText(display, f"EAR {summary['ear_mean']:.2f}  MAR {summary['mar_mean']:.2f}",
                    (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
    if collected < target:
        cv2.putText(display, f"collecting {collected}/{target}", (10, display.shape[0] - 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    cv2.putText(display, "research prototype - not for safety use", (10, display.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    return display


def main() -> int:
    args = _parse_args()
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    checkpoint, model, backbone, normalizer, use_prior, device = _load_checkpoint(
        args.checkpoint, device)
    settings = {
        "face_size": args.face_size,
        "face_margin": args.face_margin,
        "face_detection_fallback": True,
        "window_seconds": args.window_seconds,
        "ear_closed_threshold": args.ear_closed,
        "mar_yawn_threshold": args.mar_yawn,
    }
    extractor = FaceExtractor(settings)
    source = str(args.video) if args.video is not None else args.camera
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video source: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(fps * args.window_seconds / args.frames)))
    writer = None
    if args.output is not None:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (width, height))

    crops, priors, valid = [], [], []
    frame_index = 0
    probabilities = np.zeros(3, dtype=np.float32)
    summary = {name: float("nan") for name in PRIOR_ORDER}
    last_display = None
    started = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_index % stride == 0 and len(crops) < args.frames:
            result = extractor.extract(frame)
            crops.append(result.crop)
            priors.append(result.prior)
            valid.append(result.detected)
        if len(crops) == args.frames:
            probabilities, summary = _predict(
                crops, priors, valid, settings, model, backbone, normalizer,
                use_prior, device)
            crops, priors, valid = [], [], []
        last_display = _draw(frame, probabilities, summary,
                             collected=len(crops), target=args.frames)
        if writer is not None:
            writer.write(last_display)
        if not args.no_display:
            cv2.imshow("fatigue demo", last_display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        frame_index += 1
        if args.max_frames and frame_index >= args.max_frames:
            break
    cap.release()
    if writer is not None:
        writer.release()
    if not args.no_display:
        cv2.destroyAllWindows()
    extractor.close()
    print(f"processed {frame_index} frames in {time.time() - started:.1f}s")
    print(f"last probabilities: {dict(zip(CLASS_NAMES, probabilities.round(3)))}")
    print("NOTE: research prototype; not for medical or driving-safety use.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
