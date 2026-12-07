"""Efficiency report for the four model cells (W16).

Measures model-only latency: MobileNetV3-Small feature extraction for 16 frames
plus the classification head for one 5-second window.  It excludes video
decoding, face detection, and I/O, so the numbers are a lower bound on
end-to-end latency.  Run on the same device for all cells.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model.backbone import MobileNetV3FeatureExtractor
from src.model.factory import build_model
from src.model.train import CELLS


def _bench(fn, warmup: int, repeat: int) -> float:
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeat):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeat * 1000.0


def _count(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _portable(path: Path) -> str:
    """Prefer a repo-relative path so the CSV does not leak absolute paths."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=ROOT / "experiments" / "w14" / "clean" / "checkpoints")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "experiments" / "w16" / "efficiency")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu"
                          else "cpu")
    seed = 42
    checkpoints = {}
    for path in args.checkpoint_dir.glob(f"*_seed{seed}.pt"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        checkpoints[checkpoint["cell"]] = (path, checkpoint)

    backbone = MobileNetV3FeatureExtractor(pretrained=False, freeze=True).to(device).eval()
    frames = torch.randn(16, 3, 160, 160, device=device)

    def backbone_forward():
        with torch.inference_mode():
            backbone(frames)

    backbone_ms = _bench(backbone_forward, args.warmup, args.repeat)
    backbone_params = _count(backbone)

    rows = []
    for cell in CELLS:
        if cell not in checkpoints:
            continue
        path, checkpoint = checkpoints[cell]
        temporal, use_prior = CELLS[cell]
        model = build_model(checkpoint["model_config"],
                            temporal=temporal, use_prior=use_prior).to(device).eval()
        features = torch.randn(1, 16, 576, device=device)
        mask = torch.ones(1, 16, dtype=torch.bool, device=device)
        priors = torch.randn(1, 34, device=device)

        def forward():
            with torch.inference_mode():
                model(features, mask, priors if use_prior else None)

        head_ms = _bench(forward, args.warmup, args.repeat)
        head_params = _count(model)
        e2e_ms = backbone_ms + head_ms
        rows.append({
            "cell": cell,
            "seed": seed,
            "checkpoint": _portable(path),
            "device": str(device),
            "backbone_params": int(backbone_params),
            "head_params": int(head_params),
            "total_params": int(backbone_params + head_params),
            "backbone_ms_per_window": round(backbone_ms, 3),
            "head_ms_per_window": round(head_ms, 3),
            "e2e_ms_per_window": round(e2e_ms, 3),
            "windows_per_second": round(1000.0 / e2e_ms, 2),
        })
        print(f"{cell:12s} params={head_params + backbone_params:,} "
              f"backbone={backbone_ms:.2f}ms head={head_ms:.2f}ms "
              f"e2e={e2e_ms:.2f}ms {1000.0/e2e_ms:.1f} win/s")

    if not rows:
        raise SystemExit(f"no *_seed{seed}.pt checkpoints in {args.checkpoint_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "note": "model-only; excludes video decoding, face detection, and I/O",
        "frames_per_window": 16,
        "face_size": 160,
        "rows": rows,
    }
    json_path = args.output_dir / "efficiency.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    csv_path = args.output_dir / "efficiency.csv"
    import csv
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"json: {json_path}")
    print(f"csv:  {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
