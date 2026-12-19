# Lightweight Video-Based Three-Class Fatigue Detection

## 最终报告（最新版） · Latest final report

**[最终报告 PDF（27 页）](reports/final_integrated/SET4750G_Final.pdf)** · **[LaTeX 源码包 ZIP](reports/final_integrated/SET4750G_Source.zip)**

正文已整合 [V2 对照实验](v2/README.md)、[V3 时序模型](v3/README.md)和 [V4 门控、报警与迁移实验](v4/README.md)。
源码包包含排版所需的图表、XeLaTeX 编译说明和核验脚本。

[中文项目导览与版本变更](PROJECT_GUIDE.md) · [双人答辩讲稿](final_release/Defense_15min.md)

## Project overview

SET4750G deep-learning course project (Yutong Mao, Yiqi Cai).
Frozen MobileNetV3-Small features + interpretable facial priors; a 2×2 design
of temporal modeling (frame pooling vs causal GRU) × prior injection
(none vs FiLM), evaluated under subject-disjoint and within-subject protocols.

**One-line result:** on the same 22,553 windows, RF-Prior rises from 0.453 to
0.816 Macro-F1 when the protocol changes from subject-disjoint to
within-subject, and the CNN cells rise from 0.232–0.268 to 0.997–0.998. The
within-subject scores describe familiar identities. They do not establish
performance on unseen identities.

> Research prototype. Not a medical device or a driving-safety product.

---

## Presentation and earlier reports

[17-slide PowerPoint with notes](reports/defense/SET4750G_final_defense.pptx) · [Slide PDF](reports/defense/SET4750G_final_defense.pdf) · [Evidence and corrections](docs/02_周报与交接/W16_效率与外部验证/W16_交付说明_20261212.md)

- [Previous 29-page report](final_release/SET4750G_Final.pdf) · [交付说明与验收清单](final_release/START_HERE.md). Run `python final_release/verify.py` to check the archived results for this edition.
- [Original 26-page report](latex/W18_final_report.pdf). Pages 17–18 and slides 12–14 cover checkpoint latency, three-seed Grad-CAM and area-matched occlusion controls. Run `python scripts/verify_final_results.py` to verify the saved results without local model weights or videos.

## W16 evaluation · 12 December 2026

[Original local study](reports/w16/W16_report.pdf) · [Reproduction guide](reports/w16/README.md) · [External data checklist](reports/w16/NTHU.md)

The official checkpoints were timed on a laptop GPU and CPU. The Grad-CAM
audit covers 27 distinct windows and three seeds. The window controls use
UTA-RLDD. A separate [frame probe](docs/02_周报与交接/W16_效率与外部验证/W16_外部验证_20261212.md) uses 17,826
NTHU-DDD images from four people. It does not evaluate a UTA-trained classifier
on NTHU videos. A [60-fold leave-one-subject-out check](docs/02_周报与交接/W16_效率与外部验证/W16_UTA_LOSO_20261215.md)
on the same UTA cache gives RF-Prior 0.451 and visual linear probe 0.326; it is
an internal check, not an external dataset.

## W15 analysis · 12 December 2026

[Results and reproduction guide](reports/w15/README.md) · [Seven-page report](reports/w15/W15_report.pdf) · [Offline error explorer](reports/w15/W15_cases.html) · [Speaker notes](reports/w15/defense_notes.md)

The integration includes 30 seed-matched fusion pairs, 11 random-forest
conditions with an independent rerun, and all 3,323 test windows. The five
fitted models misclassified 1,007 windows in common. Removing head pose or
mouth geometry produced the largest losses in each RF run.

## Status

| Stage | Content | Where |
|---|---|---|
| W13 midterm | Report, LaTeX/PDF, Figures 1–3, dashboard | `main`, `latex/`, `figures/`, `reports/` |
| W14 corruption | Deterministic 5-condition corruption, gate probe, prior ablation, matched augmentation | branch `w14-corruption` (PR #8, canonical) |
| W15 analyses | Prior-group ablation, FiLM vs concat, RF/CNN error analysis, calibration, quality gate | [W15 evidence](reports/w15/README.md) |
| W16 | Efficiency, temperature scaling, Grad-CAM, occlusion sensitivity, NTHU-DDD frame-level external probe | `W16_*`, `scripts/`, `reports/w16/tables/`, `experiments/w16/external/` |
| W17 demo | Single-window CLI + realtime webcam/video demo + recorded fallback clip | `demo/`, `reports/defense/` |
| Final report / slides | Latest 27-page report with V2–V4 experiments and a 17-slide editable deck | [Report PDF](reports/final_integrated/SET4750G_Final.pdf) · [LaTeX source ZIP](reports/final_integrated/SET4750G_Source.zip) · [Slides](reports/defense/SET4750G_final_defense.pptx) |

Canonical numbers and "do not mix" rules:
`W15_结果口径与交接_20261207.md`.

---

## Layout

```
docs/           organized materials: proposal & literature, W9–W18 weekly notes, process records, index
archive/        duplicates, backups and empty placeholder documents
configs/        frozen YAML config
src/data/       download, preprocessing, features, splits, RF baseline
src/model/      backbone, heads (FiLM/concat/film_quality), train, metrics
scripts/        feature caches, training/eval utilities, figures
experiments/    run logs and small result CSVs (large caches/checkpoints ignored)
features/       cached features and windows.csv (local, gitignored)
splits/         frozen subject-disjoint and within-subject splits
figures/        report figures (W13 through W16)
reports/        dashboard, corruption previews, error cases, Grad-CAM
reports/final_integrated/  Latest final report and LaTeX source archive
latex/          Earlier report sources, W15 and W16 sections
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
.venv\Scripts\python -m pytest -q          # 64 passed on w15-integration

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
  noise-block control are reported separately in the supplementary stress tests.
- W15 analyses use locally retrained checkpoints; their clean baseline differs
  from the official W13 numbers by about 0.007–0.018, so only within-analysis
  comparisons are read.
- A four-person NTHU-DDD frame probe refits its classifier within NTHU.
  The separate official video protocol still needs authorized videos and labels.
- The final report builds with XeLaTeX. The offline W16 report is the original
  local experiment note and predates integration of the frame probe.
