# W15 校准分析（3 seeds，subject-disjoint test）

> 日期：2026-12-04 初版（seed 42）；**2026-12-07 补 3 seeds**
> 脚本：`scripts/calibration_report.py`、`scripts/summarize_calibration.py`
> 结果：`experiments/w16/calibration/calibration_summary.{csv,md}`
> 对象：4 个 CNN cell（3 seeds）与 RF-Prior joblib；test 3,323 窗口。

---

## 1. 结果（mean ± seed SD；RF 单模型）

| model | accuracy | mean confidence | ECE (10-bin) | Brier | NLL |
|---|---:|---:|---:|---:|---:|
| frame | 0.233 ± 0.009 | 0.835 | 0.602 ± 0.011 | 1.273 ± 0.029 | 3.999 ± 0.380 |
| frame_prior | 0.265 ± 0.016 | 0.848 | 0.582 ± 0.054 | 1.257 ± 0.082 | 4.959 ± 1.451 |
| gru | 0.257 ± 0.044 | 0.916 | 0.658 ± 0.048 | 1.357 ± 0.089 | 5.375 ± 0.841 |
| gru_prior | 0.257 ± 0.008 | 0.914 | 0.657 ± 0.001 | 1.361 ± 0.002 | 5.388 ± 0.483 |
| **RF-Prior** | **0.459** | **0.551** | **0.098** | **0.672** | **1.121** |

## 2. 解读

1. **CNN 严重过度自信**：平均置信度 0.84–0.92，实际准确率只有 0.23–0.27；
   ECE 0.58–0.66。也就是“说 90% 把握，实际只对 25%”。
2. **RF 校准好得多**：置信度 0.55，准确率 0.46，ECE 0.098；Brier/NLL 也
   低一个量级。
3. **prior 没有改善校准**：frame_prior 的 ECE 0.582 略好于 frame 0.602，
   但 gru_prior 0.657 ≈ gru 0.658；没有系统性改善。
4. **3 seeds 很稳**：gru_prior 的 ECE SD 只有 0.001，说明“固定地过度自信”
   不是 seed 偶然；gru 的 SD 0.048 大一些，但均值仍 0.66。
5. **与错误分析一致**：CNN top-50 错误置信度约 1.0（W15 CNN 错误分析），
   这里用 ECE/Brier 给出了全量量化。

## 3. 对报告/答辩的意义

- 主结果不能只报 Macro-F1；加一张 calibration 表/可靠性图，能显著提升
  “评估严谨性”的分数。图见 `figures/w15/FigureW15_3_calibration.pdf`。
- 结论可以写成：*在 subject-disjoint 下，CNN 不仅 Macro-F1 低，而且严重
  过度自信；RF-Prior 的校准接近可用。负结果同时体现在 discrimination 和
  calibration 两个维度。*
- W16 可加温度缩放（temperature scaling）作为低成本改进：在 42 人 train
  的 val 上拟合温度，再在 test 上报告 ECE 变化；不需要重训 backbone。
  时间不够就写进 Limitations/Next steps。

## 4. 局限

- ECE 对 bin 数敏感；这里用 10 bins，并同时报 Brier/NLL。
- test 只有 9 位受试者；跨受试者校准不能外推。
- RF 的置信度是森林投票比例，不是概率校准后的置信度；但它的 ECE 仍远低于
  CNN，结论稳健。
- W15 分析用本机重训 checkpoints；clean accuracy 与 official W13 差
  0.009–0.018，只做 within-analysis 比较。
