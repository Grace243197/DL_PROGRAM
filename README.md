# Lightweight Video-Based Three-Class Fatigue Detection

SET4750G deep-learning course project (Yutong Mao, Yiqi Cai).
Frozen MobileNetV3-Small features + interpretable facial priors; a 2×2 design
of temporal modeling (frame pooling vs causal GRU) × prior injection
(none vs FiLM), evaluated under subject-disjoint and within-subject protocols.

**One-line result:** on the same 22,553 windows, RF-Prior rises from 0.453 to
0.816 Macro-F1 when the protocol changes from subject-disjoint to
within-subject, and the CNN cells rise from 0.232–0.268 to 0.997–0.998. The
99% is largely protocol leakage; the controlled negative result and its
diagnosis are the contribution.

> Research prototype. Not a medical device or a driving-safety product.

---

## Status

| Stage | Content | Where |
|---|---|---|
| W13 midterm | Report, LaTeX/PDF, Figures 1–3, dashboard | `main`, `latex/`, `figures/`, `reports/` |
| W14 corruption | Deterministic 5-condition corruption, gate probe, prior ablation, matched augmentation | branch `w14-corruption` (PR #8, canonical) |
| W15 analyses | Prior-group ablation, FiLM vs concat, RF/CNN error analysis, calibration, quality gate | branch `w14-eval`, `W15_*` |
| W16 | Efficiency, temperature scaling, Grad-CAM, occlusion sensitivity, external-validation protocol | `W16_*`, `scripts/`, `reports/gradcam/` |
| W17 demo | Single-window CLI + realtime webcam/video demo | `demo/` |
| Final report / slides | Skeleton and slide outline (writing paused) | `W15_最终报告_骨架.md`, `W15_答辩PPT_大纲.md` |

Canonical numbers and "do not mix" rules:
`W15_结果口径与交接_20261207.md`.

---

## Layout

```
configs/        frozen YAML config
src/data/       download, preprocessing, features, splits, RF baseline
src/model/      backbone, heads (FiLM/concat/film_quality), train, metrics
scripts/        feature caches, training/eval utilities, figures
experiments/    run logs and small result CSVs (large caches/checkpoints ignored)
features/       cached features and windows.csv (local, gitignored)
splits/         frozen subject-disjoint and within-subject splits
figures/        report figures (W13 + W15)
reports/        dashboard, corruption previews, error cases, Grad-CAM
latex/          W13 report source + W15 results section draft
demo/           inference CLIs and realtime demo
tests/          unit tests
```

---

## Quickstart

```bash
# Environment (one canonical option)
python -m venv .venv
.venv\Scripts\pip install -r requirements-model-cu128.txt

# Tests
.venv\Scripts\python -m pytest -q          # 34 passed on w14-eval

# Rebuild features / train / evaluate
python scripts/extract_features.py --output-dir features/mobilenet_v3_small_16x576
python -m src.model.train --cell all --seeds 42 43 44
python scripts/evaluate_corruption.py      # W14 branch
python scripts/ablate_prior_groups.py      # W15
python scripts/plot_w15_figures.py
python demo/predict_window.py --checkpoint <ckpt> --npz <window.npz>
```

Full commands, frozen hashes and caveats: `W15_复现说明.md`.

---

## Key caveats

- FiLM gate is a function of the priors only; it cannot adapt to visual
  corruption. H2 is operationalised as prior-ablation sensitivity and is not
  supported (−0.02 to +0.03 Macro-F1).
- Fixed-box corruption is shortcut-prone; randomized occluders and a
  noise-block control are reported separately in the W15 appendix.
- W15 analyses use locally retrained checkpoints; their clean baseline differs
  from the official W13 numbers by 0.009–0.018, so only within-analysis
  comparisons are read.
- NTHU-DDD external validation is blocked by data access; protocol is frozen
  in `W16_外部验证协议_20261207.md`.
- The LaTeX report needs xelatex/Overleaf; this machine has no TeX.
