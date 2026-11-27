# W13 中期报告：Related Work 章节（草稿）

> 更新：2026-11-27 ｜ 负责人：两人共同 ｜ 状态：**草稿**
> 来源：Proposal §2 与参考文献 [1]–[12]；本节新增 [13]–[16] 四个方法引用。
> 说明：正文用英文写；编号沿用 Proposal，方便与已有引用合并。若报告采用
> author–year 格式，可整段转换，不影响内容。

---

## 2. Related Work

Vision-based fatigue monitoring sits at the intersection of facial-behaviour
analysis, video representation learning, and evaluation methodology. We organize
prior work along four lines and then state the gap this project addresses.

### 2.1 Facial indicators and classical methods

The classical approach computes interpretable facial indices and classifies them
with thresholds or shallow models. Eye-aspect ratio (EAR) measures eye openness
from six landmark pairs [8]; PERCLOS measures the fraction of time the eyes are
closed over a long window and remains one of the most validated behavioural
indicators of drowsiness [9]; mouth-aspect ratio (MAR) and yawn counts capture
the complementary mouth-opening cue. Surveys by Zhao et al. [1] and Hou et al.
[2] organize these methods into contact, non-contact, and hybrid families, and
report that PERCLOS combined with learned classifiers can exceed 90% accuracy.

These descriptors are attractive because they are cheap and explainable, and
because landmark geometry is relatively invariant to illumination. Their
weakness is equally clear: thresholds are subject-specific, head pose and
occlusion corrupt the landmarks, and a hand-designed statistic discards most of
the visual evidence. Our RF-Prior baseline is deliberately built on the same
descriptor family, so it serves as an interpretable reference rather than a
straw man.

### 2.2 Single-frame deep visual models

A second line replaces handcrafted indices with convolutional features.
Hassan et al. [3] benchmark attention-enhanced CNNs (SE, spatial, ECA, CBAM)
and transfer learning on NTHU-DDD, reporting 99.63% accuracy; transformer
variants reach 99.15% on eye-state classification [5]. These numbers are real
but are obtained under subject-dependent, frame-level evaluation: adjacent
frames from the same video appear in both training and test sets, and the same
subject contributes to both. Such protocols measure memorization of identity
and near-duplicate frames as much as fatigue.

### 2.3 Temporal and lightweight sequence models

Fatigue is a process, not a still image, so a third line models temporal
evolution. LiteFat [4] uses a lightweight spatio-temporal graph and reports
99.5% on YawDD yawning, but is validated on a single dataset. The UTA-RLDD
baseline temporal model [10] was introduced together with the dataset precisely
to study early drowsiness from short video segments. Transformer-based
sequence models improve accuracy but at a cost that is far from real-time (ViT
≈ 0.98 FPS in [5]).

For deployment, a **unidirectional (causal) recurrent encoder** is a pragmatic
middle ground: a single-layer GRU [13] is cheap, streams frame by frame, and
never uses future context. Our CNN-GRU cells use exactly this design, so the
temporal factor in the 2×2 grid is a lightweight streaming model rather than an
offline sequence model.

### 2.4 Prior injection and feature-wise conditioning

Multimodal and fusion methods combine visual evidence with physiological or
handcrafted signals. Ajayi et al. [6] review 78 studies and find that only 19.2%
address explainability and 12.8% personalization, with most evaluated in
single-modality, small-sample, within-subject settings. This motivates a fusion
mechanism that is both lightweight and inspectable.

Feature-wise linear modulation (FiLM) [14] conditions a visual representation on
an auxiliary vector through a learned affine transform; it was originally
proposed for visual reasoning and has since become a standard way to inject
side information without a separate fusion network. Our prior branch is a
sigmoid-gated variant of FiLM: an MLP maps the 34-d prior vector to a gate that
modulates the pooled or GRU representation, and the classifier sees
`[h, p, g ⊙ h]`. Because the gate is a vector we can log, the mechanism is
probe-able: later corruption experiments can test whether the gate relies more
on priors when appearance degrades.

The non-deep reference is a Random Forest [15] on the same prior vector. It is
not a competitor for the best score; it answers a different question — how much
signal is already present in the interpretable descriptors alone.

### 2.5 Evaluation validity, metrics, and benchmarks

The methodological literature is unambiguous that headline accuracy is inflated
by subject-dependent and frame-level protocols. Hassan et al. [7] show that
subject-independent and cross-dataset evaluation yields lower but more realistic
estimates, and recommend operational metrics (PR-AUC, recall at a fixed
false-alarm rate, calibration) over raw accuracy. Frame-level evaluation adds a
second leak because temporally adjacent near-duplicate frames cross the split.

Our design follows these recommendations:

- the primary protocol is **window-level, subject-disjoint** (42 / 9 / 9);
- every deep variant is also evaluated on a **within-subject** split, not to
  claim performance but to quantify the honesty gap (H3);
- the primary metric is **Macro-F1**, with per-class recall, balanced accuracy,
  and quadratic weighted kappa (QWK) [16] as complements;
- video-level aggregation (mean probability and majority vote) and
  subject-level bootstrap confidence intervals are reported alongside window
  metrics.

UTA-RLDD [10] is a suitable benchmark for this question: 60 subjects recorded in
realistic settings with three fatigue levels (alert, low-vigilant, drowsy), which
supports both subject-disjoint and within-subject protocols on the same data.
MediaPipe Face Mesh [11] provides the landmarks for the prior branch, and
MobileNetV3-Small [12] provides a lightweight ImageNet-pretrained frame encoder.

### 2.6 Gap and positioning

The literature leaves three things entangled:

1. temporal modeling and prior injection are usually evaluated together, so
   their separate contributions and interaction are unknown;
2. strong within-subject numbers are rarely paired with a subject-disjoint
   number on the same data, so the size of the honesty gap is anecdotal;
3. fusion is often a black-box concatenation, which makes the claimed mechanism
   untestable.

This project addresses the three points with a **2×2 factorial design**
(frame vs causal GRU) × (no prior vs FiLM-style prior), evaluated on the same
frozen features and the same windows under both splits. We do not aim to beat
99% within-subject baselines. The contribution is evidence about which design
choices survive a fair evaluation, and a mechanism probe that can later test
whether prior modulation behaves as claimed under corruption.

---

## References

> [1]–[12] 沿用 Proposal；[13]–[16] 为本节新增。提交前请按课程要求的格式
> （IEEE / APA / author–year）统一。

[1] 赵娅, 江流洋, 贾迪, 姚文达, 黄世旺. 疲劳驾驶检测研究综述. *计算机科学与探索*, 20(5):1279–1293, 2026.

[2] Y. Hou, S. Hou, M. Zhao, S. Chen. A Review of Driver Fatigue Detection Technologies. In *Proc. CISAI*, 2025.

[3] O. F. Hassan, A. F. Ibrahim, A. Gomaa, S. Alshathri, W. El-Shafai, M. A. Makhlouf, B. Hafiz. Comprehensive Benchmarking of Attention Enhanced CNNs and Transfer Learning Models for Real Time Driver Drowsiness Detection. *IEEE Access*, 2026.

[4] J. Ren, S. Ma, H. Jia, X. Xu, I. Lee, H. Fayek, X. Li, F. Xia. LiteFat: Lightweight Spatio-Temporal Graph Learning for Real-Time Driver Fatigue Detection. *arXiv:2507.21756*, 2025.

[5] O. F. Hassan, A. F. Ibrahim, A. Gomaa, M. A. Makhlouf, B. Hafiz. Real-time driver drowsiness detection using transformer architectures. *Scientific Reports*, 15:17493, 2025.

[6] O. O. Ajayi, A. M. Kurien, K. Djouani, L. Dieng. A Multimodal Systematic Review of Drivers' Fatigue Detection Methodologies, Datasets, and Models. *IEEE Access*, 2025.

[7] O. F. Hassan, A. F. Ibrahim, M. A. Makhlouf, B. Hafiz, A. Gomaa. Intelligent driver monitoring systems: a survey of drowsiness detection technologies for road safety. *Artificial Intelligence Review*, 59:137, 2026.

[8] T. Soukupová, J. Čech. Real-Time Eye Blink Detection using Facial Landmarks. In *Proc. CVWW*, 2016.

[9] D. F. Dinges, R. Grace. PERCLOS: A valid psychophysiological measure of alertness as assessed by psychomotor vigilance. *Tech. Report FHWA-MCRT-98-006*, 1998.

[10] R. Ghoddoosian, M. Galib, V. Athitsos. A Realistic Dataset and Baseline Temporal Model for Early Drowsiness Detection. In *Proc. CVPR Workshops*, 2019.

[11] C. Lugaresi et al. MediaPipe: A Framework for Building Perception Pipelines. *arXiv:1906.08172*, 2019.

[12] A. Howard et al. Searching for MobileNetV3. In *Proc. ICCV*, 2019.

[13] K. Cho, B. van Merriënboer, C. Gulcehre, D. Bahdanau, F. Bougares, H. Schwenk, Y. Bengio. Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation. In *Proc. EMNLP*, 2014.

[14] E. Perez, F. Strub, H. de Vries, V. Dumoulin, A. Courville. FiLM: Visual Reasoning with a General Conditioning Layer. In *Proc. AAAI*, 2018.

[15] L. Breiman. Random Forests. *Machine Learning*, 45(1):5–32, 2001.

[16] J. Cohen. Weighted kappa: Nominal scale agreement with provision for scaled disagreement or partial credit. *Psychological Bulletin*, 70(4):213–220, 1968.

---

## 合稿说明

- 若报告篇幅有限，可把 §2.1–§2.4 压成两段（facial indices + deep/temporal/fusion），
  §2.5–§2.6 保留，因为 H3 的方法论动机在这里。
- 所有数字（99.63%、99.5%、19.2%、12.8%）转引自 Proposal 与所引文献，提交前
  建议抽查原文。
- 若 Related Work 与 Introduction 重复，把 §2.6 的 gap 段落留在 Introduction，
  本节只保留文献脉络。
