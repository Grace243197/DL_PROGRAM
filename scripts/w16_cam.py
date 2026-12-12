"""Official GRU-prior Grad-CAM and paired, pixel-matched occlusion checks.

Use the first accepted window per held-out video. The raw faces stay local.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

if __package__:
    from . import w16_models as w
else:
    import w16_models as w

from src.data.corruptions import corrupt_frames


def matched_masks(kind, rng, trials=5):
    white = np.full((1, 160, 160, 3), 255, np.uint8)
    fixed = corrupt_frames(white, kind + "_occlusion")[0, :, :, 0] == 0
    y, x = np.where(fixed)
    masks = [fixed]
    offsets = []
    for _ in range(1000):
        dy = int(rng.integers(-y.min(), 160 - y.max()))
        dx = int(rng.integers(-x.min(), 160 - x.max()))
        shifted = np.roll(fixed, (dy, dx), axis=(0, 1))
        if (dy, dx) in offsets or (shifted & fixed).any():
            continue
        masks.append(shifted)
        offsets.append((dy, dx))
        if len(offsets) == trials:
            return masks, [(0, 0)] + offsets
    raise RuntimeError("unable to place non-overlapping control masks")


def gradcam(model, encoder, batch):
    images, valid, prior = batch
    if model.training or encoder.training:
        raise ValueError("Grad-CAM requires eval mode")
    with torch.no_grad():
        spatial = encoder.features(images)
        pooled = encoder.pool(spatial).flatten(1)[None]
        baseline = model(pooled, valid, prior).logits.softmax(-1)[0]
        target = int(baseline.argmax())
    # Gradients start at the feature map. Keep evaluation behavior even for a CUDA GRU.
    spatial = spatial.detach().requires_grad_()
    with torch.backends.cudnn.flags(enabled=False):
        logits = model(encoder.pool(spatial).flatten(1)[None], valid, prior).logits
        score = logits[0, target]
        gradient, = torch.autograd.grad(score, spatial)
    err = float((logits.detach().softmax(-1)[0] - baseline).abs().max())
    if err > 1e-4 or int(logits.argmax()) != target:
        raise ValueError(f"CAM forward differs from normal inference by {err}")
    cam = (gradient.mean((2, 3), keepdim=True) * spatial.detach()).sum(1).relu()
    if cam.shape != (16, 5, 5) or not torch.isfinite(cam).all():
        raise ValueError("unexpected CAM")
    cam = cam * valid[0, :, None, None]
    peak = cam.max().item()
    # One scale per window, not a new scale for each low-signal frame.
    return cam.cpu().numpy() / max(peak, 1e-12), baseline.cpu().numpy(), target, peak, err


def overlays(rows, out):
    fig, axes = plt.subplots(3, 4, figsize=(8.9, 7.25))
    for r, (frames, heat, label, pred, prob) in enumerate(rows):
        for j, t in enumerate((0, 5, 10, 15)):
            ax = axes[r, j]
            ax.imshow(frames[t, :, :, ::-1])
            ax.imshow(heat[t], vmin=0, vmax=1, cmap="inferno", interpolation="bilinear",
                      extent=(-.5, 159.5, 159.5, -.5), alpha=.47)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"Frame {t}", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"True: {label}\nPred: {pred}\np = {prob:.3f}",
                              rotation=0, ha="right", va="center", labelpad=10, fontsize=9)
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.subplots_adjust(left=.20, right=.99, top=.89, bottom=.07, hspace=.05, wspace=.03)
    fig.suptitle("GRU + priors   /   subject 07   /   seed 42", y=.978, fontsize=14, weight="bold")
    fig.text(.5, .025, "Predicted-class Grad-CAM on 5 × 5 feature maps. Each row shares one scale.",
             ha="center", color="#384c60", fontsize=9)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint-dir", type=Path, default=w.DEFAULT)
    ap.add_argument("--manifest", type=Path, default=w.ROOT / "features/windows.csv")
    ap.add_argument("--out", type=Path, default=w.TABLES)
    ap.add_argument("--device", default="cpu", help="CPU keeps GRU forward and backward on the same backend.")
    ap.add_argument("--local-overlays", action="store_true",
                    help="Write the 3 first-subject example rows locally, outside the results tables")
    args = ap.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    encoder = w.backbone(device)
    test = w.samples(args.manifest)
    args.out.mkdir(parents=True, exist_ok=True)
    cam_rows, occ, examples, maps, meta = [], [], [], [], {"device": str(device), "target": "predicted logit"}
    for seed in (42, 43, 44):
        model, norm, settings, ident = w.head(args.checkpoint_dir, "gru_prior", seed, device)
        meta[str(seed)] = ident
        rng = np.random.default_rng(20261212)
        for row in test.itertuples():
            raw = w.read_window(w.ROOT / row.npz_path)
            batch = w.tensors(*raw, norm, settings, True, device)
            expected = norm.transform(np.array([[getattr(row, c) for c in norm.columns]]))
            np.testing.assert_allclose(batch[2].cpu().numpy(), expected, atol=1e-5)
            cam, p, target, peak, err = gradcam(model, encoder, batch)
            label = w.LABELS[target]
            base = dict(subject_id=row.subject_id, video_key=row.video_key, window=row.window_index,
                        seed=seed, truth=row.class_name, pred=label, confidence=float(p[target]))
            cam_rows.append(dict(**base, peak=peak, active_frames=int((cam.max((1, 2)) > 0).sum()),
                                 max_probability_difference=err, correct=label == row.class_name))
            maps.append(cam)
            if row.subject_id == "07" and seed == 42:
                examples.append((raw[0], cam, row.class_name, label, p[target]))
            for kind in ("eye", "mouth"):
                masks, offsets = matched_masks(kind, rng)
                for trial, (mask, (dy, dx)) in enumerate(zip(masks, offsets)):
                    frames = raw[0].copy()
                    frames[:, mask] = 0
                    images = w.tensors(frames, raw[1], raw[2], norm, settings, False, device)[0]
                    with torch.inference_mode():
                        new_p = float(w.predict(model, encoder, (images, *batch[1:]))[target])
                    occ.append(dict(**base, kind=kind, trial=trial, pixels=int(mask.sum()),
                                    dy=dy, dx=dx, masked_p=new_p, drop=float(p[target]) - new_p))
        print("Verified", len(test), "windows on seed", seed, flush=True)
    data = pd.DataFrame(occ)
    keys = ["subject_id", "video_key", "window", "seed", "kind"]
    table = data.pivot(index=keys, columns="trial", values="drop")
    pairs = pd.DataFrame({"fixed_drop": table[0], "control_drop": table.loc[:, 1:5].mean(axis=1)})
    pairs["excess_drop"] = pairs.fixed_drop - pairs.control_drop
    # First average repeated fits of the same window, then videos for each subject.
    by_subject = pairs.groupby(level=["subject_id", "kind"]).mean().reset_index()
    for name, frame in [("cam_windows", pd.DataFrame(cam_rows)), ("mask_trials", data),
                        ("mask_pairs", pairs.reset_index()), ("mask_subjects", by_subject)]:
        frame.to_csv(args.out / f"{name}.csv", index=False, lineterminator="\n")
    arr = np.stack(maps).astype(np.float32)
    np.savez_compressed(args.out / "cam_maps.npz", heatmaps=arr)
    (args.out / "cam_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    if args.local_overlays:
        overlays(examples, args.out.parent / "local_examples.png")
    print(by_subject.groupby("kind").mean(numeric_only=True))


if __name__ == "__main__":
    main()
