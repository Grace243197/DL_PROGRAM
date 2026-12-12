# W15 FiLM vs concat 消融（3 seeds）

> 日期：2026-12-04
> 训练：clean cache，`frame_prior` / `gru_prior`，3 seeds（42/43/44），
> 冻结配方；concat 只改 fusion 方式。
> 评测：clean + 4 个 fixed-corruption cache，window Macro-F1。
> 结果：`experiments/w15/concat/runs.csv`、
> `experiments/w15/concat/corruption_eval.csv`；
> FiLM 行来自 `experiments/w14/corruption_eval.csv`。
>
> **注意**：这里的 4 个 fixed-corruption cache 由旧版
> `extract_corruption_cache.py` 生成（low_light = ×0.35、Gaussian blur、
> 矩形黑带），与 `src/data/corruptions.py` 的 W14 canonical 语义
> （gamma+CLAHE、15 px motion blur、椭圆）不同。两者 cache 目录同名，
> 不要用新版 `extract_features.py --corruption` 覆盖旧 cache；
> `build_augmix_cache.py` 已拒绝未带 `corruption_impl` 的旧 cache。

---

## 1. 主表（mean ± seed SD）

| cell | fusion | clean | low_light | blur | eye_occ | mouth_occ |
|---|---|---:|---:|---:|---:|---:|
| frame_prior | FiLM | **0.2620 ± 0.0131** | **0.2351 ± 0.0161** | 0.1836 ± 0.0137 | 0.1785 ± 0.0107 | 0.2875 ± 0.0399 |
| frame_prior | concat | 0.2435 ± 0.0103 | 0.2258 ± 0.0110 | **0.1902 ± 0.0096** | **0.2015 ± 0.0072** | **0.3127 ± 0.0062** |
| gru_prior | FiLM | **0.2504 ± 0.0066** | **0.2745 ± 0.0258** | 0.1812 ± 0.0256 | 0.1900 ± 0.0389 | 0.2903 ± 0.0417 |
| gru_prior | concat | 0.2281 ± 0.0342 | 0.2335 ± 0.0229 | **0.2404 ± 0.0347** | **0.2133 ± 0.0610** | **0.3042 ± 0.0160** |

## 2. 结论

1. **clean / low_light 上 FiLM 更好**：frame_prior +0.0185，gru_prior
   +0.0223（clean）；low_light 同样是 FiLM 更高。
2. **blur / eye / mouth 上 concat 更好**：frame_prior 的 blur +0.0066、
   eye +0.0230、mouth +0.0252；gru_prior 的 blur +0.0593、eye +0.0232、
   mouth +0.0139。
3. **方向在两个 cell 上一致**：FiLM 在 clean 分布上更强，concat 在
   corruption 下更稳。这不是 seed 噪声，因为两个 cell、三个条件方向一致。
4. **但这不等于 concat 更“鲁棒”**：fixed-box corruption 下所有模型都会
   向 drowsy 塌缩（见 `W14_Corruption评测_20261204.md` §4）。concat 的
   优势更可能是“更容易忽略 priors / 更少依赖先验 gate”，而不是“更好地
   利用先验”。
5. **对 H2 的含义**：FiLM 的 prior-only gate 不能在视觉退化时调节；concat
   没有 gate，直接把 priors 拼进 head，反而在 corruption 下少掉一点。
   这支持“当前 FiLM 设计没有实现自适应先验注入”，而不是“先验注入无效”。

## 3. 报告写法建议

- 主表放 clean 与 subject-disjoint 主结果；FiLM vs concat 放 W15 消融表。
- 文字：*FiLM improves clean subject-disjoint Macro-F1 by ~0.02 over
  concat, but concat degrades less under blur/occlusion; the two fusion
  modes trade clean accuracy for shift robustness, and neither supports the
  strong H2 claim that the gate adapts to visual degradation.*
- 不要写“concat 更鲁棒”就结束；要接 gate 诊断：gate 是 prior-only，
  corruption 下 gate 统计不变。

## 4. 局限

- 只有 clean-trained；matched training 未做。
- corruption 是 fixed-box，存在 shortcut；随机遮挡已另作附录，未混入本表。
- 3 seeds，test 9 位受试者；Δ 的 seed SD 在 0.01–0.06。
