# W15 校准分析（seed 42，subject-disjoint test）

> 日期：2026-12-04
> 脚本：`scripts/calibration_report.py`
> 结果：`experiments/w16/calibration/*.json`
> 对象：4 个 CNN cell（clean seed 42）与 RF-Prior joblib；test 3,323 窗口。

---

## 1. 结果

| model | accuracy | mean confidence | ECE (10-bin) | Brier | NLL |
|---|---:|---:|---:|---:|---:|
| frame | 0.225 | 0.818 | 0.593 | 1.252 | 3.837 |
| frame_prior | 0.247 | 0.891 | 0.644 | 1.350 | 6.634 |
| gru | 0.299 | 0.916 | 0.617 | 1.281 | 4.748 |
| gru_prior | 0.251 | 0.907 | 0.656 | 1.363 | 5.210 |
| **RF-Prior** | **0.459** | **0.551** | **0.098** | **0.672** | **1.121** |

## 2. 解读

1. **CNN 严重过度自信**：平均置信度 0.82–0.92，实际准确率只有 0.23–0.30；
   ECE 0.59–0.66。也就是“说 90% 把握，实际只对 25%”。
2. **RF 校准好得多**：置信度 0.55，准确率 0.46，ECE 0.098；Brier/NLL 也
   低一个量级。
3. **prior 没有改善校准**：frame_prior 的 ECE 0.644 比 frame 0.593 更差；
   gru_prior 0.656 比 gru 0.617 更差。先验注入在这个设置下没有让模型更
   “知道自己不知道”。
4. **与错误分析一致**：CNN top-50 错误置信度约 1.0（W15 CNN 错误分析），
   这里用 ECE/Brier 给出了全量量化。

## 3. 对报告/答辩的意义

- 主结果不能只报 Macro-F1；加一张 calibration 表/可靠性图，能显著提升
  “评估严谨性”的分数。
- 结论可以写成：*在 subject-disjoint 下，CNN 不仅 Macro-F1 低，而且严重
  过度自信；RF-Prior 的校准接近可用。负结果同时体现在 discrimination 和
  calibration 两个维度。*
- W16 可加温度缩放（temperature scaling）作为低成本改进：在 42 人 train
  的 val 上拟合温度，再在 test 上报告 ECE 变化；不需要重训 backbone。

## 4. 局限

- 只有 seed 42；3 seeds 的校准要补。
- ECE 对 bin 数敏感；这里用 10 bins，并同时报 Brier/NLL。
- test 只有 9 位受试者；跨受试者校准不能外推。
- RF 的置信度是森林投票比例，不是概率校准后的置信度；但它的 ECE 仍远低于
  CNN，结论稳健。
