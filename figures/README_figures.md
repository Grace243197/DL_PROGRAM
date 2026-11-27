# W13 中期报告图件说明

> 更新：2026-11-27 ｜ 脚本：`scripts/plot_figure2_confusion.py`、
> `scripts/plot_figure3_macro_f1.py` ｜ 共享样式：`scripts/report_figure_style.py`

## 图件契约与结论

### Figure 1 — Architecture

- **核心结论**：展示 2×2 设计的完整前向路径：视觉分支（face crops →
  MobileNetV3-Small → causal GRU）、先验分支（34-d 窗口统计 → MLP gate）、
  FiLM 融合与三分类输出；RF-Prior 作为同一先验向量的非深基线。
- **面板角色**：单幅 schematic；不是数据面板，无误差棒/统计检验。
- **输入**：无外部数据；脚本本身是唯一来源。
- **输出**：`Figure1_architecture.{svg,pdf,png,tiff}`；
  `Figure1_architecture.collision-audit.json`。

**Caption（可直接用）**

> **Figure 1.** Architecture of the proposed FiLM-fusion fatigue classifier.
> A 5-s window of 16 face crops is encoded by a frozen MobileNetV3-Small and a
> causal GRU (visual branch). MediaPipe landmarks produce per-frame EAR, MAR,
> ECR, blink, yawn, and head-pose descriptors, summarized into a 34-d window
> vector *p* and mapped to a gate *g* = σ(*W*ₚ*p*) (prior branch). The
> classifier sees [*h*; *p*; *g* × *h*] (× denotes element-wise
> multiplication). The dashed path is the RF-Prior baseline. The 2×2 design
> varies temporal modeling (frame pooling vs causal GRU) and prior injection
> (absent vs FiLM); * marks the full proposed cell, CNN-GRU-Fusion.

### Figure 2 — Subject-disjoint confusion matrices

- **核心结论**：subject-disjoint 下 RF-Prior 的优势主要来自 Alert 召回；
  最佳 CNN 把 Alert 大量判成 Low-vigilant / Drowsy。
- **面板角色**：a = RF 基线；b = 最佳 CNN（CNN-GRU-Fusion），同一行归一化
  色标，直接对比失败模式。
- **输入**：`results/rf_prior_full_20261107T132621Z.json`；
  `experiments/main/runs.csv` 的 `log_path` 指向的
  `experiments/main/logs/*_gru_prior_seed{42,43,44}.json`。
- **统计口径**：3 seeds 的混淆矩阵按计数平均，再按真实类归一化；
  单元格数字为行百分比。
- **输出**：`Figure2_confusion_matrices.{svg,pdf,png,tiff}`；
  `Figure2_confusion_matrices.alignment.json`（面板对齐 QA）；
  `source_data/Figure2_confusion_counts.csv`（逐 seed + 均值）；
  `source_data/Figure2_panel_metrics.csv`。

**Caption（可直接用）**

> **Figure 2.** Subject-disjoint test confusion matrices for RF-Prior (a) and
> the best CNN cell, CNN-GRU-Fusion (b). Matrices are 3-seed means,
> row-normalized; cell values are percentages of the true class. RF-Prior
> retains 45% alert recall, whereas the CNN collapses alert into
> low-vigilant and drowsy. Test Macro-F1 is 0.453 for RF-Prior and 0.268 for
> CNN-GRU-Fusion (n = 3 seeds).

### Figure 3 — Within-subject vs subject-disjoint Macro-F1

- **核心结论**：同一批模型在 within-subject 下全部大幅升高，CNN 接近饱和；
  within 分数是同受试者/同视频泄漏的上界，不是部署性能。
- **面板角色**：单面板分组柱状图；深色 = subject-disjoint（主口径），
  浅色 = within-subject（上界）；Δ 标注 = within − subject-disjoint。
- **输入**：`experiments/main/runs.csv`、`experiments/within/runs.csv`、
  `results/rf_prior_full_20261107T132621Z.json`、
  `results/rf_prior_full_within_20261126T071228Z.json`。
- **统计口径**：3 seeds 均值 ± seed SD；误差棒为 SD；n = 3。
- **输出**：`Figure3_within_vs_disjoint.{svg,pdf,png,tiff}`；
  `source_data/Figure3_macro_f1.csv`。

**Caption（可直接用）**

> **Figure 3.** Window-level test Macro-F1 under the subject-disjoint (dark)
> and within-subject (light) splits, mean ± seed SD (n = 3). Delta labels show
> within − subject-disjoint. The within-subject split shares subjects and
> videos across train, validation, and test, so its scores are an upper bound
> on leakage rather than deployment performance. The dashed line is the
> majority-class baseline (0.167).

## 复现

```bash
# Figure 1 (schematic; no data inputs)
python scripts/plot_figure1_architecture.py

# Figure 2 (panel-alignment QA needs the external helper)
export NATURE_FIGURE_SCRIPTS=/path/to/nature-figure/scripts
python scripts/plot_figure2_confusion.py

# Figure 3 (single panel; no alignment gate needed)
python scripts/plot_figure3_macro_f1.py
```

Figure 2 的混淆矩阵来自本地 per-run JSON 日志；这些日志按项目约定不入库。
已入库的 `source_data/Figure2_confusion_counts.csv` 是逐 seed 的持久记录，
可直接核对图中每个单元格。Figure 3 完全可由仓库内的 CSV/JSON 复现。

## QA 结果（2026-11-27）

| 检查 | Figure 1 | Figure 2 | Figure 3 |
|---|---|---|---|
| 源文件预检 `validate_figure.py` | 20 pass / 1 warn / 0 fail | 20 pass / 1 warn / 0 fail | 20 pass / 1 warn / 0 fail |
| 面板对齐 `audit_panel_alignment` | 单幅 schematic，不适用 | **PASS**（1 comparison, 0 fail, 0 warn） | 单面板，不适用 |
| PDF 文字 ≥5 pt `audit_pdf_text.py` | **PASS**（0 below minimum） | **PASS**（0 below minimum） | **PASS**（0 below minimum） |
| 渲染碰撞 `audit_figure_collisions.py` | **PASS**（0 fail, 0 warn） | **PASS**（0 fail, 0 warn） | **PASS**（0 fail, 0 warn） |
| 最终物理尺寸 | 160.4 × 87.5 mm | 183 × 80 mm | 160 × 85 mm |
| 字体 / 可编辑文本 | Arial / 6.4–7.4 pt / SVG text, PDF fonttype 42 | Arial / 7 pt / 同左 | Arial / 7 pt / 同左 |

**保留的 WARN**

1. Figure 1：宽度 160 mm 不是 89/183 mm 的期刊默认列宽；这是报告中的
   单栏/自定义宽度，按报告排版使用即可。
2. Figure 2：静态预检提示“seed 聚合没有误差棒”。混淆矩阵是 3-seed 均值，
   不叠加误差棒；图内已注明 “3-seed mean”，逐 seed 计数在 source CSV 中。
3. Figure 3：宽度 160 mm 不是 89/183 mm 的期刊默认列宽；这是中期报告的
   自定义宽度，按报告排版使用即可。

## 文件清单

```
figures/
  Figure1_architecture.svg / .pdf / .png / .tiff
  Figure1_architecture.collision-audit.json
  Figure2_confusion_matrices.svg / .pdf / .png / .tiff
  Figure2_confusion_matrices.alignment.json / .alignment.svg
  Figure2_confusion_matrices.collision-audit.json
  Figure3_within_vs_disjoint.svg / .pdf / .png / .tiff
  Figure3_within_vs_disjoint.collision-audit.json
  source_data/
    Figure2_confusion_counts.csv
    Figure2_panel_metrics.csv
    Figure3_macro_f1.csv
```

TIFF 为 600 dpi 投稿用，体积较大（约 30 MB/张），默认不入库；PDF/SVG/PNG
与 QA JSON 入库。
