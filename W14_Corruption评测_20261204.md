# W14 Corruption 评测（3 seeds）

> 日期：2026-12-03 初版（seed 42）；**2026-12-04 补全 3 seeds**
> 脚本：`scripts/extract_corruption_cache.py`、`scripts/eval_corruption.py`、
> `scripts/summarize_corruption.py`
> 结果：`experiments/w14/corruption_eval.csv`（60 行 = 4 cells × 3 seeds ×
> 5 conditions）、`experiments/w14/corruption_summary.{csv,md}`
> 预览图：`reports/corruption_preview/`
> 状态：**clean-trained 模型的 corruption 评测已完成**；matched training 与
> randomized occlusion 未做。

---

## 1. 设置

- 训练：clean cache，4 个 cell，seeds 42/43/44，冻结 W13 配方
  （30 epochs, early-stop patience 5, batch 64, lr 1e-3）。
- 测试：同一批 test 窗口，换成 corruption cache 的 MobileNet 特征；
  **priors 保持 clean（oracle priors）**。
- Corruption（BGR 帧上，固定参数）：
  - `low_light`：像素 ×0.35；
  - `blur`：Gaussian 7×7, σ=2.0；
  - `eye_occlusion`：黑色带 y 38–82, x 18–142；
  - `mouth_occlusion`：黑色带 y 92–132, x 52–118。
- 指标：window Macro-F1（mean ± seed SD）；Δ = 同 seed corruption − clean，
  再对 3 seeds 取均值。

## 2. 主表（3 seeds）

| cell | clean | low_light | blur | eye_occlusion | mouth_occlusion |
|---|---:|---:|---:|---:|---:|
| frame | 0.2256 ± 0.0111 | 0.2266 ± 0.0154 (+0.001) | 0.1646 ± 0.0093 (−0.061) | 0.1604 ± 0.0087 (−0.065) | 0.3096 ± 0.0234 (+0.084) |
| frame_prior | 0.2620 ± 0.0131 | 0.2351 ± 0.0161 (−0.027) | 0.1836 ± 0.0137 (−0.078) | 0.1785 ± 0.0107 (−0.084) | 0.2875 ± 0.0399 (+0.025) |
| gru | 0.2434 ± 0.0409 | 0.2602 ± 0.0264 (+0.017) | 0.1951 ± 0.0223 (−0.048) | 0.1812 ± 0.0399 (−0.062) | 0.2681 ± 0.0837 (+0.025) |
| gru_prior | 0.2504 ± 0.0066 | 0.2745 ± 0.0258 (+0.024) | 0.1812 ± 0.0256 (−0.069) | 0.1900 ± 0.0389 (−0.060) | 0.2903 ± 0.0417 (+0.040) |

## 3. 最重要的修正：seed-42 的“先验抗 eye occlusion”不成立

seed 42 单跑时，`gru_prior` 在 eye occlusion 下只掉 −0.017，而 `gru` 掉
−0.111，看起来像“先验缓解视觉退化”。**补到 3 seeds 后这个差异消失**：

| cell | eye Δ（3 seeds） |
|---|---:|
| gru | −0.062 ± 0.078 |
| gru_prior | −0.060 ± 0.043 |

方向仍然略好，但差异（0.002）远小于 seed SD，不能作为 H2 证据。这是今天
最重要的“评测纠偏”：**单 seed 的机制结论必须用 3 seeds 复核**。

## 4. 失败模式：所有 corruption 都向 drowsy 塌缩

3-seed 均值：

| cell / condition | alert recall | low recall | drowsy recall | QWK |
|---|---:|---:|---:|---:|
| frame clean | 0.115 | 0.269 | 0.314 | −0.180 |
| frame blur | 0.044 | 0.024 | 0.663 | −0.115 |
| frame eye | 0.000 | 0.011 | 0.861 | −0.043 |
| frame mouth | 0.294 | 0.075 | 0.704 | +0.119 |
| gru clean | 0.107 | 0.275 | 0.387 | −0.156 |
| gru blur | 0.061 | 0.080 | 0.638 | −0.106 |
| gru eye | 0.004 | 0.095 | 0.761 | −0.086 |
| gru mouth | 0.216 | 0.096 | 0.670 | +0.022 |
| gru_prior clean | 0.165 | 0.295 | 0.309 | −0.123 |
| gru_prior blur | 0.048 | 0.088 | 0.566 | −0.117 |
| gru_prior eye | 0.002 | 0.059 | 0.861 | −0.010 |
| gru_prior mouth | 0.163 | 0.142 | 0.724 | +0.097 |

- `blur` 与 `eye_occlusion` 下 alert recall 接近 0，drowsy recall 0.57–0.86；
  模型不是“识别疲劳”，而是“看到退化就判 drowsy”。
- `mouth_occlusion` 下 Macro-F1 反而上升（frame +0.084，gru_prior +0.040），
  但 low-vigilant recall 只有 0.04–0.14；这是固定黑块 shortcut，不是鲁棒性。
- QWK 在 clean 与 blur/eye 下仍多为负；不要只报 Macro-F1。

## 5. 结论

1. **clean-trained 模型对 corruption 没有鲁棒性**：blur/eye 掉 0.05–0.08，
   且塌缩成 drowsy；mouth 的“提升”是 shortcut。
2. **prior injection 没有一致的鲁棒性收益**：4 个 cell 的 Δ 方向不稳定，
   3-seed 后 eye 的优势消失；H2 的“视觉退化时更依赖先验”没有被支持。
3. **fixed-box occlusion 不可用**：模型能检测固定黑块并利用它。必须改成
   randomized occluder（位置/纹理/大小随窗口变化）或自然遮挡，并加一个
   “随机噪声块”对照。
4. **oracle priors + prior-only gate**：见 `W14_Gate机制诊断_20261203.md`；
   clean 与 corruption 的 gate 统计逐位相同，当前架构无法表达“视觉退化 →
   更依赖先验”。

## 6. 随机遮挡后续（2026-12-04 已补）

randomized occlusion + noise_block 对照已完成，详见
`W14_随机遮挡评测_20261204.md`。一句话：

- randomized 后 fixed eye 的 0.160–0.190 回升到 0.217–0.264，fixed mouth
  的“提升”从 0.310 回落到 0.269；**fixed-box 的极端结果是 shortcut**。
- 但 randomized 下模型仍向 drowsy 塌缩，low-vigilant 被牺牲；
  `noise_block` 与 mouth_rand 接近，说明“任何 patch”都有类似效果。
- prior cells 的 rand eye Δ 方向不一致（+0.011 / +0.002 / −0.026 / −0.019），
  仍不支持 H2。

## 7. 下一步

1. matched training：在 randomized occlusion cache 上重训 prior cells，
   看能否恢复 low-vigilant，而不是只学会“预测 drowsy”。
2. 更强 quality 信号 + matched training，再检验 quality-conditioned gate。
3. 如果时间不够，最终报告口径：*randomized occlusion 下所有 cell 仍失败，
   corruption 不是当前瓶颈；瓶颈是 subject-disjoint 迁移与冻结表征。*
