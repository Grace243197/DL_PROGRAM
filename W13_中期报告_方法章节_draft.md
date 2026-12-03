# W13 中期报告：模型与方法章节（草稿）

> 更新：2026-11-27 ｜ 负责人：蔡 ｜ 状态：**草稿**，待与毛的数据/结果章节合稿
> 口径来源：`configs/default.yaml`、`src/model/{backbone,heads,factory,train,metrics}.py`、
> `README_W11.md`、`W13_中期结果表_draft.md`
> 说明：正文用英文写，便于直接并入报告；§7 是给 Results/Discussion 的模型侧解释，
> 毛可以按需裁剪或移入结果章节。

---

## 1. Problem setting and data

We study three-class driver-state recognition on UTA-RLDD: **alert** (label 0),
**low-vigilant** (5), and **drowsy** (10). The unit of prediction is a
non-overlapping 5-second window. Each window contains 16 sampled face crops at
160×160, plus 34 window-level descriptors produced by the data pipeline. A window
is retained only if at least 12 of its 16 frames contain a detected face; the
accepted-window manifest contains **22,553 windows from 60 subjects**.

We evaluate under two protocols:

- **subject-disjoint (primary)**: 42 / 9 / 9 subjects for train / validation /
  test (seed 20261105). All windows of a subject stay in exactly one split.
- **within-subject (H3 contrast)**: within each `(subject_id, label)` group,
  windows are ordered by source file and window index, shuffled with seed
  20261105, and assigned 70 / 15 / 15. All 60 subjects appear in all three
  splits, so this protocol measures how much the same-subject / same-video
  overlap inflates scores. The original subject-disjoint `split` column is not
  modified; the new assignment is stored in `within_split`.

The dataset pipeline, face detection, window QC, and prior extraction are the
data-side contribution and are described in the data chapter. This chapter starts
from the frozen accepted-window manifest.

## 2. Frozen visual representation

The visual encoder is **MobileNetV3-Small** pretrained on ImageNet-1K. The
classification head is removed; the remaining convolutional trunk is followed by
global average pooling, producing a **576-dimensional feature per frame**. Both
the weights and the BatchNorm statistics are frozen (`requires_grad=False`,
eval mode), and no augmentation is applied.

All frame features are computed once and cached as a `(22,553, 16, 576)` float16
array (≈415 MB). Every model cell and both split protocols reuse this cache, so
differences between cells come only from the head design:

- training is cheap enough to run 4 cells × 3 seeds × 2 splits;
- the backbone cannot overfit the 42 training subjects, isolating the
  representation-vs-head question;
- the cache is aligned with `features/windows.csv` by `npz_path` and `cache_row`.

Frames with no detected face are never treated as real inputs: a boolean
`valid_mask` marks them, and both heads aggregate only over valid frames.

## 3. Window priors

Each window carries **34 numeric descriptors**: detection failure rate; validity
ratios, mean/std/min/max/trend for eye-aspect-ratio (EAR), mouth-aspect-ratio
(MAR), and head pose (pitch, yaw, roll); and sampled event counts for eye
closures, blinks, and yawns.

Priors are standardized with **train-split statistics only** (mean/std computed
per column; non-finite values replaced by the train mean). The same normalizer is
then applied to validation and test, so no test information enters the input
pipeline. This is the same prior representation used by the RF baseline, which
makes the CNN-vs-RF comparison fair at the input level.

## 4. A 2×2 design: temporal context × prior injection

We separate two design questions:

|  | no prior | with prior |
|---|---|---|
| frame-level pooling | CNN-Frame (`frame`) | CNN-Frame-Prior (`frame_prior`) |
| temporal GRU | CNN-GRU (`gru`) | CNN-GRU-Fusion (`gru_prior`) |

All four cells share the 576-d cached features, the prior normalizer, the MLP
head width (128), dropout (0.2), and the training recipe.

**Frame-level cell.** Valid frame features are averaged with a masked mean
(average only over frames with a detected face), then passed to a two-layer MLP
`576 → 128 → 3` with ReLU and dropout.

**Temporal cell.** Invalid frames are removed, the remaining sequence is
processed by a **single-layer, unidirectional GRU** (hidden size 128), and the
last hidden state is classified. The GRU is causal within the 5-second window:
it only uses current and past frames, never future ones. Packed sequences avoid
padding and holes from missing detections.

**Prior injection (FiLM).** A small MLP maps the 34-d prior vector to a
feature-sized gate, `g = σ(W₂ ReLU(W₁ z))`, with hidden width 64. The pooled
(or GRU) representation `h` is modulated as `h' = g ⊙ h`, and the classifier
receives the concatenation `[h, z, h']`. For the frame cell the gate is
576-dimensional; for the GRU cell it is 128-dimensional. The implementation is a
sigmoid gate rather than a full affine FiLM (no per-channel bias); we keep the
name FiLM for consistency with the code. The gate is exposed by the model, which
allows the mechanism probe in §6.

The `concat` fusion (plain concatenation of `h` and `z`) exists as an ablation,
but the main comparison uses the pre-registered `film` setting for all
prior-bearing cells.

## 5. Training protocol

The recipe is fixed **before** seeing test results and is not tuned on the
9-subject validation or test splits:

| Item | Setting |
|---|---|
| optimizer | AdamW |
| learning rate | 1e-3 |
| weight decay | 1e-4 |
| batch size | 64 |
| max epochs | 30 |
| early stopping | patience 5 on validation Macro-F1 |
| checkpoint | best validation Macro-F1 |
| precision | AMP (CUDA) |
| seeds | 42, 43, 44 (one seed per run) |
| backbone | frozen |

Hyperparameter sensitivity was checked with **5-fold subject-level
cross-validation on the 42 training subjects only** (80 validation-only runs:
5 folds × 8 configs × 2 prior cells). The CV-best configurations improved
validation Macro-F1 by +0.061 (`frame_prior`) and +0.029 (`gru_prior`), both
within fold noise (Wilcoxon p = 0.125 and 0.313). Per the pre-agreed rule, the
default recipe above remains the main configuration; CV-best settings are
reported only as a sensitivity analysis. No test split was used for selection.

## 6. Evaluation protocol

**Primary metric: window-level Macro-F1**, computed over the three classes with
equal weight. We also report per-class recall, accuracy, balanced accuracy, and
quadratic weighted kappa (QWK). Macro-F1 is primary because the classes are near
balanced and because the failure mode of interest is a collapsed minority class
(alert), which accuracy hides.

**Video-level aggregation.** Test windows are grouped by `video_key`; each video
inherits its single label. Two aggregations are reported:

- **mean probability**: average the window softmax probabilities, then take the
  arg-max;
- **majority vote**: take the most frequent window prediction.

Video-level Macro-F1 is reported for CNN cells. The RF baseline currently has no
video-level output, so that cell is marked “—”.

**Subject-level bootstrap 95% CI.** We resample whole subjects with replacement
(1,000 draws, seed 20261105) and recompute the metric on the concatenated
windows of the sampled subjects. Resampling subjects rather than windows respects
the within-subject correlation; the CI is percentile-based. The same procedure
is applied to window Macro-F1 and to both video-level aggregations.

**Baselines.** RF-Prior is a RandomForest (300 trees, `min_samples_leaf=2`) on
the same 34 priors; it is the strongest prior-only baseline and the main
reference point. The majority-class baseline (0.167 test Macro-F1) is reported
as a floor. A linear probe (StandardScaler + logistic regression) on the cached
features checks whether the frozen representation itself carries the signal.

## 7. Model-side interpretation (for Results / Discussion)

These are the claims the model chapter supports; numbers are from
`experiments/main/runs.csv`, `experiments/within/runs.csv`, and
`experiments/cv/`.

**7.1 Frozen features are the bottleneck, not the pipeline.** Under
subject-disjoint evaluation, RF-Prior reaches **0.453 ± 0.003** test Macro-F1,
while the four CNN cells reach only **0.232–0.268**. A linear probe on the same
cached features lands at **0.22–0.24** test, essentially the same range as the
trained heads. Video-level aggregation does not rescue the result (0.224–0.277),
and test QWK is negative for every CNN cell. The limitation is therefore the
frozen ImageNet representation and/or subject shift, not the data contract,
labels, masks, or cache alignment.

**7.2 The failure mode is alert recall.** Under subject-disjoint evaluation, CNN
alert recall is **0.079–0.210**, versus **0.452** for RF-Prior. Prior injection
lifts it from 0.135 to 0.210 (frame) and from 0.079 to 0.169 (GRU), but not close
to the RF baseline. Low-vigilant recall is comparable or slightly higher for the
GRU cells (up to 0.368) than for RF (0.352), so macro-F1 is dragged down mainly
by the collapsed alert class, not by low-vigilant errors.

**7.3 The 2×2 effects are small.** On subject-disjoint test, the temporal effect
(GRU − Frame) is **+0.0180 ± 0.0111** and points the same way for all three
seeds; the prior effect is **+0.0180 ± 0.0250** and flips sign for seed 42; the
interaction is **−0.0049 ± 0.0225**. H1 (“temporal context helps a little”) gets
weak support; H2 (“prior injection helps”) is not established. These are
descriptive seed-level estimates, not significance tests; n = 3.

**7.4 Within-subject scores are saturated and must not be read as performance.**
On the frozen within-subject split, RF-Prior rises to **0.816 ± 0.004**, and the
four CNN cells rise to **0.997–0.998** (video-level 1.000, QWK ≈ 0.997–0.998).
The honest gap H3 is **+0.363** for RF and **+0.730–0.765** for the CNN cells.
The near-perfect CNN scores reflect shared subjects and shared videos across
splits, not transferable driver-state recognition. Consequently, H1/H2 are read
on the subject-disjoint split; the within split is used only as the H3 contrast.

**7.5 Why the 9-subject validation cannot select models.** An exploratory
16-config grid selected a configuration with validation Macro-F1 0.503, which
then scored only **0.175** on test, below the default recipe (validation 0.419 /
test 0.247). Model selection therefore uses the 42-subject, 5-fold CV; the
9-subject validation is used only for early stopping.

## 8. Reproducibility and environment

- Code and config: `src/model/`, `scripts/extract_features.py`,
  `scripts/run_subject_cv.py`, `scripts/summarize_within.py`,
  `configs/default.yaml`; split protocol in `splits/README_within.md`.
- Run logs: `experiments/main/runs.csv` (12 subject-disjoint runs),
  `experiments/within/runs.csv` (12 within runs),
  `experiments/within/summary.csv` (cell-level means/SDs),
  `experiments/cv/` (80 validation-only CV runs).
- Each log row records the git commit, config SHA-256, split column, split
  hash, seed, window counts, metrics, checkpoint path, and log path.
- Frozen artifacts: `features/windows.csv` SHA-256
  `2782e8a0…5d5a87`; `splits/within_subject_split.csv` SHA-256
  `43bcc072…c96a45` (LF-canonical; `.gitattributes` keeps CSV checkouts LF).
- Environment: Python 3.10.22, torch 2.14.1+cu126, torchvision 0.29.1+cu126,
  RTX 4060 Laptop 8 GB, conda `dl_env`; `pytest -q` → 25 passed.
- A cross-machine reproduction of CNN-Frame (subject-disjoint, seed 42) on
  torch 2.11.0+cu128 / RTX 5060 gave test Macro-F1 0.2196 vs 0.2285 here
  (Δ ≈ 0.009), consistent in trend; the `dl_env` numbers are the official ones.

## 9. Limitations and claims we do not make

- We do **not** claim real-world driving performance from the within-subject
  numbers; they quantify leakage, not deployment accuracy.
- We do **not** claim the CNN design is better than RF-Prior; on the primary
  subject-disjoint protocol it is clearly worse.
- The subject-disjoint test split has been evaluated repeatedly during
  exploration, so its numbers are **exploratory**. The within test was evaluated
  only with the default configuration (4 cells × 3 seeds) and was not used for
  selection, but it is no longer a never-touched holdout.
- The backbone is frozen. Fine-tuning is a post-midterm decision; if attempted,
  hyperparameters will still be selected with subject-level CV on the 42
  training subjects.
- The 5-second windows are non-overlapping, but adjacent windows still share
  temporal context; the within-subject split does not remove this correlation.

---

## 附：合稿清单

- [ ] 与毛确认主表口径：窗口级 Macro-F1 为主，视频级为辅；subject-disjoint
      test 标 exploratory。
- [ ] 把 §1–§6 并入报告的 Method / Experimental Setup 章节。
- [ ] 把 §7.1–§7.5 的结论并入 Results / Discussion；若毛的数据章节已覆盖
      同一数字，保留一处即可。
- [ ] 统一术语：`low_vigilant`（代码）↔ “low-vigilant”（正文）。
- [ ] 确认报告语言和引用格式后，补 Related Work 引用（MobileNetV3、FiLM、
      UTA-RLDD、QWK）。
