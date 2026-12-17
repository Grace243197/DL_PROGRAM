# W14 Matched Training（gru_prior，3 seeds）

> 日期：2026-12-04
> 训练：`gru_prior`，在 `eye_occlusion_rand` / `mouth_occlusion_rand` cache 上
> 重训（matched training），3 seeds；其余配方冻结。
> 评测：同 corruption + clean；与 clean-trained 的 `gru_prior` 对照。
> 结果：`experiments/w14/matched/runs.csv`、
> `experiments/w14/matched/corruption_eval.csv`。

---

## 1. 结果（3 seeds 均值）

| condition | clean F1（matched 模型） | matched F1 | clean-trained on same corruption | Δ vs clean-trained | alert | low | drowsy |
|---|---:|---:|---:|---:|---:|---:|---:|
| eye_occlusion_rand | 0.2567 | **0.2701** | 0.2315 | **+0.0386** | 0.063 | 0.361 | 0.461 |
| mouth_occlusion_rand | 0.2601 | 0.2655 | 0.2650 | +0.0005 | 0.163 | 0.318 | 0.339 |

对照（clean-trained gru_prior，3 seeds）：
- eye_rand：F1 0.2315，alert 0.089，low 0.113，drowsy 0.651。
- mouth_rand：F1 0.2650，alert 0.270，low 0.031，drowsy 0.678。

## 2. 解读

1. **eye_rand 的 matched training 有效**：F1 +0.039；low-vigilant recall 从
   0.113 恢复到 0.361，drowsy 从 0.651 降到 0.461。说明 clean-trained 的
   eye 塌缩至少部分是**可修复的分布偏移**，不是模型完全没学到 low-vigilant。
2. **mouth_rand 的 matched training 只是重分配**：F1 几乎不变（+0.0005）；
   low 从 0.031 升到 0.318，但 alert 从 0.270 降到 0.163。模型在三类之间
   重新分配召回，没有整体提升。
3. **matched 没有超过 clean**：matched 模型的 clean F1 0.257–0.260，
   clean-trained 是 0.250；提升很小，且是在同 corruption 上评测。
4. **alert 仍然差**：matched 后 alert recall 0.06–0.16，核心的
   subject-disjoint / alert 失败没有解决。

## 3. 对项目叙事的意义

- corruption 实验的负结果要分两层：
  1. **clean-trained 的塌缩**有 shortcut/分布偏移成分，matched training 能
     部分修复（尤其 eye_rand 的 low-vigilant）；
  2. 但**修复的是“别只预测 drowsy”**，不是“跨受试者识别 alert”。后者仍是
     冻结表征 + subject shift 的问题。
- 最终报告可以写：*matched training recovers low-vigilant recall under
  randomized eye occlusion (0.11 → 0.36), but alert recall remains 0.06–0.16;
  corruption adaptation does not solve the subject-disjoint bottleneck.*
- 不建议把 matched 模型放进主表；它是 W14 的机制/诊断实验。

## 4. 局限

- 只在 `gru_prior` 上做；其他 cell 未做 matched。
- 只在**同一种** corruption 上训练和评测，没有跨 corruption 泛化。
- 3 seeds，test 9 位受试者；Δ 的 seed SD 可能在 0.02–0.04。
- priors 仍是 clean（oracle priors），没有模拟 MediaPipe 退化。
