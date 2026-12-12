"""Time real 16-frame inputs. Distinguish device forward, NPZ replay and repeat landmark work."""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

if __package__:
    from . import w16_models as w
else:
    import w16_models as w

from src.data.facial_features import FaceExtractor


def cpu_name():
    if platform.processor():
        return platform.processor()
    if platform.system() == "Windows":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.machine()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark(device, fn, warmup, count):
    for i in range(warmup):
        fn(i)
    sync(device)
    times = []
    for i in range(count):
        start = time.perf_counter_ns()
        result = fn(i)
        sync(device)
        times.append((time.perf_counter_ns() - start) / 1e6)
        if not torch.isfinite(result).all().item():
            raise ValueError("non-finite prediction")
    return np.array(times)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--devices", nargs="+", default=["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    ap.add_argument("--checkpoint-dir", type=Path, default=w.DEFAULT)
    ap.add_argument("--manifest", type=Path, default=w.ROOT / "features/windows.csv")
    ap.add_argument("--output-dir", type=Path, default=w.TABLES)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=10)
    args = ap.parse_args()
    if min(args.rounds, args.threads) < 1 or args.warmup < 0:
        ap.error("invalid timing settings")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    test = w.samples(args.manifest)
    paths = [w.ROOT / p for p in test.npz_path]
    raw = [w.read_window(p) for p in paths]
    n = len(paths)
    out = args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    meta = dict(torch=str(torch.__version__), opencv=cv2.__version__, python=platform.python_version(),
                cpu=cpu_name(), torch_threads=args.threads, precision="FP32",
                gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                window_seconds=5, sampled_frames=16, checkpoints={}, warmup=args.warmup,
                batch_windows=1, repeats_per_video=args.rounds, devices=args.devices,
                note="No camera, codec, stream buffering or raw-video decoding. Inputs are saved crops.")
    summaries, runs = [], []
    for device_name in args.devices:
        device = torch.device(device_name)
        encoder = w.backbone(device)
        for cell, (_, use_prior) in w.CELLS.items():
            model, norm, settings, ident = w.head(args.checkpoint_dir, cell, 42, device)
            meta["checkpoints"][cell] = ident
            params = [sum(p.numel() for p in net.parameters()) for net in (encoder, model)]
            with torch.inference_mode():
                ready = [w.tensors(*window, norm, settings, use_prior, device) for window in raw]

                def forward(i):
                    return w.predict(model, encoder, ready[i % n])

                def replay(i):
                    inputs = w.tensors(*w.read_window(paths[i % n]), norm, settings, use_prior, device)
                    return w.predict(model, encoder, inputs).cpu()

                for path, fn in [("model", forward), ("npz_replay", replay)]:
                    t = benchmark(device, fn, args.warmup, args.rounds * n)
                    summaries.append(dict(device=device_name, cell=cell, scope=path, n=len(t),
                                          backbone_params=params[0], head_params=params[1],
                                          total_params=sum(params), mean_ms=t.mean(),
                                          p50_ms=np.median(t), p95_ms=np.percentile(t, 95),
                                          windows_s=1000 / t.mean(), sampled_frames_s=16000 / t.mean()))
                    for k, ms in enumerate(t):
                        runs.append([device_name, cell, path, k // n, test.iloc[k % n].video_key, ms])
                    print(device_name, cell, path, "mean %.2f p95 %.2f ms" %
                          (t.mean(), np.percentile(t, 95)), flush=True)
    # Deliberately separate from replay: these inputs have already been aligned once.
    prep = []
    with FaceExtractor(settings) as detector:
        def rerun(frames):
            detector.last_box = None
            items = [detector.extract(frame) for frame in frames]
            mask = np.array([a.detected for a in items])
            w.summarize_priors(np.stack([a.prior for a in items]), mask, settings)
            return int(mask.sum())
        rerun(raw[0][0])
        for row, window in zip(test.itertuples(), raw):
            start = time.perf_counter_ns()
            valid = rerun(window[0])
            prep.append([row.video_key, valid, (time.perf_counter_ns() - start) / 1e6])
    for stem, df in [
        ("timing", pd.DataFrame(summaries)),
        ("latency_trials", pd.DataFrame(runs, columns=["device", "cell", "scope", "round",
                                                       "video_key", "ms"])),
        ("landmark_replay", pd.DataFrame(prep, columns=["video_key", "valid_frames", "ms"])),
    ]:
        df.to_csv(out / f"{stem}.csv", index=False, float_format="%.8f", lineterminator="\n")
    (out / "timing_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
