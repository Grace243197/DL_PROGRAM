# W13 中期报告：数据与结果章节（毛定稿）

> 更新：2026-12-03 ｜ 负责人：毛 ｜ 状态：**毛定稿**（数字已逐表核对）
> 数据来源：`features/windows.csv`、`experiments/main/runs.csv`、
> `experiments/within/runs.csv`、`experiments/within/summary.csv`、
> `experiments/cv/`、`results/rf_prior_full_*.json`
> 说明：初稿由蔡按现有结果整理；毛已核对全部计数、划分、哈希与主表数字，
> 正文用英文写，表格标题可直接用。

---

## 3. Data and Experimental Setup

### 3.1 Dataset and preprocessing

We use **UTA-RLDD**, a real-life driver-drowsiness dataset with 60 subjects and
three fatigue levels: *alert* (label 0), *low-vigilant* (5), and *drowsy* (10).
All 182 source videos were decoded successfully. Each video is cut into
non-overlapping 5-second windows; 16 frames are sampled uniformly per window,
the face is detected with MediaPipe Face Mesh, cropped and aligned to 160×160,
and 34 window-level descriptors are computed (EAR, MAR, ECR, head pose,
blink/yawn event counts, and detection-failure rate).

A window is retained only if at least 12 of its 16 frames contain a detected
face, applied identically to every split. This leaves **22,553 accepted windows**
and excludes **76**; the excluded windows are listed in
`features/windows_qc_excluded.csv` with the QC reason. The class distribution is
near-balanced:

| Split (subject-disjoint) | Subjects | Videos | Windows | Alert | Low-vigilant | Drowsy |
|---|---:|---:|---:|---:|---:|---:|
| train | 42 | 127 | 15,609 | 5,222 | 5,234 | 5,153 |
| validation | 9 | 28 | 3,621 | 1,138 | 1,179 | 1,304 |
| test | 9 | 27 | 3,323 | 1,099 | 1,112 | 1,112 |
| **total** | **60** | **182** | **22,553** | **7,459** | **7,525** | **7,569** |

The mean window-level detection-failure rate is 0.060% / 0.136% / 0.006% for
train / validation / test under the subject-disjoint split, and 0.061% / 0.081%
/ 0.065% under the within split; no split approaches the pre-registered 10%
stop line. One video (subject 49, drowsy) had a 20.9% video-level failure rate
from genuine head-down occlusion; the uniform QC rule excluded 69 of its 234
windows and kept the rest. The 76 excluded windows are audited in
`features/windows_qc_excluded.csv`.

### 3.2 Splits

**Primary (subject-disjoint).** 42 / 9 / 9 subjects for train / validation /
test, seed 20261105, frozen in `splits/subject_split.json`. Every window of a
subject stays in exactly one split, so no subject identity or video content
crosses the boundary. This is the primary protocol for H1/H2 and for all
performance claims.

**H3 contrast (within-subject).** Within each `(subject_id, label)` group,
windows are sorted by source file and window index, shuffled with seed
20261105, and assigned 70 / 15 / 15, frozen in
`splits/within_subject_split.csv` (SHA-256 `43bcc072…c96a45`). All 60 subjects
appear in all three splits; the original subject-disjoint `split` column is
unchanged and a separate `within_split` column is added. This protocol is used
**only** to quantify the within-vs-disjoint gap; it is not used for model
selection or performance claims.

| Within split | Subjects | Windows | Alert | Low-vigilant | Drowsy |
|---|---:|---:|---:|---:|---:|
| train | 60 | 15,797 | 5,227 | 5,269 | 5,301 |
| validation | 60 | 3,378 | 1,116 | 1,128 | 1,134 |
| test | 60 | 3,378 | 1,116 | 1,128 | 1,134 |

The within split contains 180 `(subject_id, label)` groups; group sizes range
from 85 to 228 windows (median 122), so even the smallest group contributes at
least 12 validation and 12 test windows.

The 5-second windows are non-overlapping, but adjacent windows still share
temporal context. This residual correlation is disclosed rather than hidden; it
is one reason the within-subject numbers saturate.

### 3.3 Models and training protocol

The full model description is in the Method chapter. In brief: a frozen
ImageNet-pretrained MobileNetV3-Small produces 576-d frame features; the four
cells are (frame vs causal GRU) × (no prior vs FiLM-style prior). A Random
Forest on the 34 priors (`n_estimators=300`, `min_samples_leaf=2`) is the
non-deep reference. The default training recipe is AdamW, lr 1e-3, weight decay
1e-4, batch 64, at most 30 epochs, early stopping with patience 5 on validation
Macro-F1, three seeds (42/43/44), AMP on CUDA. Hyperparameters were fixed before
test evaluation; the 9-subject validation is used only for early stopping.

### 3.4 Metrics and statistical protocol

The primary metric is **window-level Macro-F1** over the three classes. We also
report per-class recall, accuracy, balanced accuracy, and quadratic weighted
kappa (QWK). For CNN cells, window predictions are aggregated to videos by mean
probability and by majority vote, and video-level Macro-F1 is reported. All
window and video metrics include **subject-level bootstrap 95% confidence
intervals** (1,000 resamples of whole subjects, seed 20261105). The RF baseline
currently has no video-level output and is marked “—” in those columns.

Model selection uses **5-fold subject-level cross-validation on the 42 training
subjects only** (80 validation-only runs). The subject-disjoint test split was
evaluated repeatedly during exploration and is therefore labelled
**exploratory**, not a clean holdout.

## 4. Results

### 4.1 Subject-disjoint: RF-Prior remains the strongest model

| Model | val Macro-F1 | test Macro-F1 | test video (mean-prob) | test QWK | test 95% CI |
|---|---:|---:|---:|---:|---:|
| **RF-Prior** | 0.433 ± 0.002 | **0.453 ± 0.003** | — | 0.170 | — |
| CNN-Frame | 0.371 ± 0.006 | 0.232 ± 0.015 | 0.228 | −0.175 | 0.153–0.299 |
| CNN-Frame-Prior | 0.434 ± 0.008 | 0.253 ± 0.023 | 0.235 | −0.126 | 0.167–0.331 |
| CNN-GRU | 0.388 ± 0.021 | 0.253 ± 0.013 | 0.277 | −0.113 | 0.181–0.327 |
| CNN-GRU-Fusion | 0.439 ± 0.023 | **0.268 ± 0.021** | 0.224 | −0.052 | 0.183–0.348 |
| Majority class | — | 0.167 | — | 0 | — |

The result is a **strict negative result**. All four CNN cells are far below
RF-Prior; the best CNN (GRU-Fusion) reaches 0.268 against 0.453. Video-level
aggregation does not rescue the gap (0.224–0.277), and test QWK is negative for
every CNN cell, meaning the predicted ordinal ranking is worse than chance even
where class accuracy is not.

### 4.2 The failure mode is alert recall

| Model | Alert | Low-vigilant | Drowsy |
|---|---:|---:|---:|
| RF-Prior | **0.452** | 0.352 | **0.567** |
| CNN-Frame | 0.135 | 0.269 | 0.306 |
| CNN-Frame-Prior | 0.210 | 0.355 | 0.213 |
| CNN-GRU | 0.079 | 0.368 | 0.371 |
| CNN-GRU-Fusion | 0.169 | 0.327 | 0.356 |

Under subject-disjoint evaluation, CNN **alert recall collapses to 0.079–0.210**;
RF-Prior reaches 0.452. Prior injection lifts alert recall from 0.135 to 0.210
(frame) and from 0.079 to 0.169 (GRU), but not close to RF. Low-vigilant recall
is comparable or slightly higher for the GRU cells (up to 0.368) than for RF
(0.352). The Macro-F1 gap is therefore driven mainly by the collapsed alert
class, not by low-vigilant confusion.

### 4.3 Within-subject contrast (H3): the honesty gap

| Model | subject-disjoint test | within test | gap |
|---|---:|---:|---:|
| RF-Prior | 0.453 | 0.816 ± 0.004 | **+0.363** |
| CNN-Frame | 0.232 | 0.9973 ± 0.0003 | **+0.765** |
| CNN-Frame-Prior | 0.253 | 0.9972 ± 0.0010 | **+0.744** |
| CNN-GRU | 0.253 | 0.9982 ± 0.0005 | **+0.746** |
| CNN-GRU-Fusion | 0.268 | 0.9981 ± 0.0002 | **+0.730** |

On the within-subject split every model saturates: RF rises from 0.453 to 0.816,
and all four CNN cells rise to **0.997–0.998** with video-level Macro-F1 1.000
and QWK 0.997–0.998. This is not evidence of near-perfect fatigue detection. On
this split the same subjects and the same videos contribute windows to train,
validation, and test, so the task largely reduces to recognizing identity and
recording conditions. The within numbers are reported as the size of the
**honest gap**, not as deployment performance. This gap is the central H3
evidence, and it is why H1/H2 are read only on the subject-disjoint split.

### 4.4 The 2×2 effects are small

| Effect (subject-disjoint test) | Mean ± seed SD | Three seeds |
|---|---:|---|
| Temporal (GRU − Frame) | **+0.0180 ± 0.0111** | +0.0298 / +0.0164 / +0.0078 |
| Prior (Prior − No prior) | +0.0180 ± 0.0250 | −0.0108 / +0.0312 / +0.0337 |
| Interaction | −0.0049 ± 0.0225 | −0.0192 / −0.0165 / +0.0211 |

The temporal effect is positive for all three seeds but only +0.018; H1
(“temporal context helps a little”) gets weak support. The prior effect flips
sign for seed 42 and is swamped by seed noise; the interaction is unclear. H2 is
not established by the main comparison. These are descriptive seed-level
estimates with n = 3, not significance tests.

On the within-subject split the same effects are +0.0009 ± 0.0004 (temporal),
−0.0001 ± 0.0005 (prior), and +0.0000 ± 0.0015 (interaction). All four cells
are saturated, so the within 2×2 is uninformative about H1/H2; it only confirms
that the within protocol compresses design differences.

### 4.5 Reliability checks

Three checks support the interpretation that the bottleneck is the frozen
representation and the evaluation protocol, not the data pipeline:

1. **Linear probe.** StandardScaler + logistic regression on the same cached
   features reaches validation Macro-F1 ≈ 0.33–0.34 and test ≈ 0.22–0.24,
   essentially the same range as the trained heads. The signal is limited by the
   frozen ImageNet features.
2. **5-fold subject-level CV.** On the 42 training subjects, the CV-best
   configurations improve validation Macro-F1 by +0.061 (`frame_prior`) and
   +0.029 (`gru_prior`) over the default (fold-noise level; Wilcoxon p = 0.125
   and 0.313). Per the pre-agreed rule, the default recipe remains the main
   configuration.
3. **The 9-subject validation cannot select models.** An exploratory 16-config
   grid chose a configuration with validation Macro-F1 0.503 that then scored
   **0.175** on test, below the default recipe (validation 0.419 / test 0.247).
   This is why model selection uses subject-level CV instead.

### 4.6 Caveats that must be stated in the report

1. **Test-peeking.** The subject-disjoint test split was used in exploratory
   seed-42 runs, the 16-config tuning grid, and the 12-run main comparison. Its
   numbers are exploratory. The within test was evaluated only with the default
   4 × 3 configuration and was not used for selection, but it is not a
   never-touched holdout either.
2. **9-subject validation is too small** for model selection; it is used only
   for early stopping. Selection uses the 42-subject CV.
3. **Within-subject saturation** comes from shared subjects and videos; do not
   present 0.997–0.998 as real driving performance.
4. **Descriptor approximations.** ECR, blink, and yawn counts are sampled from
   16 frames per 5-second window and cannot resolve all short blinks; head pose
   uses approximate camera intrinsics and is not a calibrated physical angle;
   windowing uses the nominal FPS reported by OpenCV.
5. **Frozen backbone.** Whether fine-tuning the backbone changes the negative
   result is a post-midterm question. If attempted, hyperparameters will still be
   selected with subject-level CV on the 42 training subjects.
6. **Environment variance.** A cross-machine reproduction of CNN-Frame
   (subject-disjoint, seed 42) on torch 2.11.0+cu128 / RTX 5060 gave test
   Macro-F1 0.2196 vs 0.2285 on the official `dl_env` (torch 2.14.1+cu126);
   the gap is ≈0.009 and the trend is consistent.

## 5. Tables and figures to include

| Item | Content | Source |
|---|---|---|
| Table 1 | Dataset and split counts (this document §3.1–3.2) | `features/windows.csv`, `splits/*` |
| Table 2 | Subject-disjoint main comparison (§4.1) | `experiments/main/runs.csv` |
| Table 3 | Per-class recall (§4.2) | same |
| Table 4 | Within-vs-disjoint H3 table (§4.3) | `experiments/within/runs.csv` |
| Table 5 | 2×2 effects (§4.4) | `experiments/main/runs.csv` |
| Figure 1 | Method/architecture diagram | `figures/Figure1_architecture.pdf`（`scripts/plot_figure1_architecture.py`） |
| Figure 2 | Confusion matrices, subject-disjoint best CNN vs RF | `figures/Figure2_confusion_matrices.pdf`（`scripts/plot_figure2_confusion.py`） |
| Figure 3 | Within vs subject-disjoint Macro-F1 bar chart | `figures/Figure3_within_vs_disjoint.pdf`（`scripts/plot_figure3_macro_f1.py`） |
| Figure 4 (optional) | FiLM gate distribution on within test | probe script (W14) |

---

## 毛定稿说明（2026-12-03）

- 本节已由毛定稿；数字已与 `features/windows.csv`、`experiments/main/runs.csv`、
  `experiments/within/runs.csv`、`experiments/within/summary.csv` 核对。
- §4.1–§4.4 与 `W13_中期结果表_draft.md` 是同一批数字；报告里只保留一处
  表格，正文引用即可。
- §4.6 的 caveats 保留，尤其是 test-peeking、within 饱和、9 人 val 与描述子
  近似。
- Figure 1–3 已生成并入 `figures/`；图注、复现命令和 QA 结果见
  `figures/README_figures.md`。Figure 2 的逐 seed 混淆矩阵已存为
  `figures/source_data/Figure2_confusion_counts.csv`；三张图均已由毛目视核对。
