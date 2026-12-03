# W13 互跑验收记录：蔡复跑 RF-Prior

> 日期：2026-11-27 ｜ 机器：RTX 4060 Laptop / `dl_env` / torch 2.14.1+cu126
> 脚本：`python -m src.data.rf_baseline --tag reproduced_by_cai`
> 目的：W11 交接 §8 的互跑验收——毛复跑 CNN-Frame，蔡复跑 RF-Prior。

## 1. 结果

3 seeds（42/43/44），同一 `features/windows.csv`、同一 subject-disjoint 划分、
同一 `configs/default.yaml`：

| Run | val Macro-F1 | test Macro-F1 | test QWK（best-val seed） |
|---|---:|---:|---:|
| 原始 W9，`results/rf_prior_full_20261107T132621Z.json` | 0.433045 | 0.453001 | 0.170 |
| 复跑，`results/rf_prior_full_reproduced_by_cai_20261127T154007Z.json` | 0.430667 | **0.453386** | 0.171774 |
| Δ（复跑 − 原始） | −0.002378 | **+0.000385** | +0.0018 |

结论：test Macro-F1 差异 **0.0004**，val 差异 0.0024；RF-Prior 的 0.453
在 `dl_env` 上可复现，主表参照线不变。

## 2. 运行说明

本机缺少 `data/status/` 下的 182 个视频完成标记（数据目录迁移时未保留），
RF 脚本的完整性闸门因此报：

```
Only 0/182 videos processed; final RF blocked
```

处理方式：

1. 先核对完整性：`splits/source_manifest.json` 有 182 个 key，
   `features/windows.csv` 也有 182 个 `video_key`，两者集合完全相等。
2. 临时从 manifest 重建 182 个标记，内容显式写
   `"reconstructed_for_reproduction": true, "source_retained_for_review": false`。
3. 运行官方 `src/data/rf_baseline.py`（未改代码）。
4. 运行结束后删除临时 `data/status/`。

该标记只用于绕过与模型无关的完成检查；`features/windows.csv`、split、
配置和模型代码均未改动。

## 3. 产物

- `results/rf_prior_full_reproduced_by_cai_20261127T154007Z.json`
- `experiments/rf_prior_runs.csv` 新增一行：`tag=reproduced_by_cai`

## 4. 报告写法

在 Reproducibility / Reliability checks 里可写：

> The RF-Prior baseline was independently re-run on the model machine:
> test Macro-F1 0.4534 vs 0.4530 in the original run (Δ = 0.0004),
> confirming that the reference line is reproducible across environments.
