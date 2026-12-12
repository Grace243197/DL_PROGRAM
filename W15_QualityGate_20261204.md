# W15 Quality-conditioned gate 试验（3 seeds）

> 日期：2026-12-04
> 代码：`src/model/heads.py` 新增 `fusion="film_quality"`；gate 输入 =
> `[priors, visual_quality]`，visual_quality = `[log1p(||pooled||), temporal_std]`。
> 训练：clean cache，`frame_prior` / `gru_prior`，3 seeds；其余配方冻结。
> 评测：clean + 4 个 fixed-corruption cache。
> 结果：`experiments/w15/film_quality/runs.csv`、
> `experiments/w15/film_quality/corruption_eval.csv`、`.../gate/*.json`。
>
> **2026-12-12 修正**：`visual_quality` 的 `temporal_std` 原先对全部 16 帧
> 计算、未使用 `valid_mask`，检出失败帧会造成虚假的 std 尖峰。代码已改为
> masked variance；下表是修正前训练的结果，保留为历史负结果，未重训。
> `film_quality` 的结论（gate 仍不随视觉退化而改变）不依赖这个数值细节。

---

## 1. 主表（3 seeds，mean ± seed SD）

| cell | fusion | clean | low_light | blur | eye_occ | mouth_occ |
|---|---|---:|---:|---:|---:|---:|
| frame_prior | film | **0.262 ± 0.013** | **0.235 ± 0.016** | 0.184 ± 0.014 | 0.179 ± 0.011 | 0.287 ± 0.040 |
| frame_prior | concat | 0.244 ± 0.010 | 0.226 ± 0.011 | 0.190 ± 0.010 | **0.202 ± 0.007** | 0.313 ± 0.006 |
| frame_prior | film_quality | 0.248 ± 0.006 | 0.205 ± 0.001 | **0.198 ± 0.022** | 0.189 ± 0.012 | **0.315 ± 0.013** |
| gru_prior | film | 0.250 ± 0.007 | 0.274 ± 0.026 | 0.181 ± 0.026 | 0.190 ± 0.039 | 0.290 ± 0.042 |
| gru_prior | concat | 0.228 ± 0.034 | 0.233 ± 0.023 | **0.240 ± 0.035** | 0.213 ± 0.061 | 0.304 ± 0.016 |
| gru_prior | film_quality | **0.287 ± 0.045** | **0.284 ± 0.019** | 0.225 ± 0.007 | **0.214 ± 0.029** | **0.365 ± 0.036** |

## 2. 解读

### 2.1 frame_prior：quality gate 没有明确收益
- clean 低于 FiLM（0.248 vs 0.262），low_light 最差（0.205）。
- blur / mouth 略好，eye 介于 FiLM 与 concat 之间。
- 没有一致方向；不要用它替换 FiLM。

### 2.2 gru_prior：clean/eye/mouth 均值最高，但要谨慎
- clean 0.287 vs FiLM 0.250（+0.037），low 0.284 vs 0.274（+0.010），
  eye 0.214 vs 0.190（+0.024），mouth 0.365 vs 0.290（+0.075）。
- blur 0.225 < concat 0.240，但 > FiLM 0.181。
- 逐 seed 对 FiLM 的 clean 差：−0.004 / +0.077 / +0.037；均值 +0.037、
  SD 0.041，2/3 为正。**不显著，不能宣称稳定提升**。
- seed 43 的 0.329 是明显高点；可能是 seed 运气。

## 3. 机制检查：gate 并没有真的“看视觉”

同一 `gru_prior` seed-42 film_quality checkpoint，gate 统计：

| condition | gate mean | gate std | low-sat | high-sat |
|---|---:|---:|---:|---:|
| clean | 0.5799 | 0.1827 | 0.02% | 0.15% |
| blur | 0.5798 | 0.1825 | 0.02% | 0.15% |
| eye_occlusion | 0.5814 | 0.1842 | 0.02% | 0.16% |

差异只有 0.0015，基本不变。说明：

1. `visual_quality = [log1p(norm), temporal_std]` 在 MobileNet 特征上对
   corruption 不敏感；
2. 模型只在 clean 上训练，没有压力去使用 quality 输入；
3. 因此“加了 quality 输入”不等于“gate 会在退化时调整”。要做真正的机制
   检验，需要 **matched/augmented training**（让模型见过退化）和更强的
   quality 信号（例如分类熵、特征与训练均值的距离、检测失败率）。

## 4. 结论

- `film_quality` 的代码路径已实现并有测试（全库 34 passed），但当前版本
  不是一个可宣称的改进。
- 最稳妥的报告口径：**FiLM 在 clean 上最好，concat 在 corruption 下更稳；
  加 visual quality 输入不自动产生自适应 gate**。
- 下一步：matched training + 更强 quality 信号；否则不要把 quality gate
  写进主结果。

## 5. 复现

```bash
python -m src.model.train --cell gru_prior --fusion film_quality --seeds 42 43 44 \
  --experiment-log experiments/w15/film_quality/runs.csv \
  --checkpoint-dir experiments/w15/film_quality/checkpoints \
  --log-dir experiments/w15/film_quality/logs
python scripts/eval_corruption.py --checkpoint <ckpt> --cache-dir <cache> \
  --label <label> --bootstrap-n 100 \
  --summary experiments/w15/film_quality/corruption_eval.csv
```
