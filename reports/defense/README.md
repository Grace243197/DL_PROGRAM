# 答辩材料包（2026-12-12）

> 研究原型，不是医疗或驾驶安全产品。演示只用于课程答辩。

## 文件

| 文件 | 用途 |
|---|---|
| `SET4750G_final_defense.pptx` | 14 页答辩 PPT（可编辑，含讲者备注） |
| `SET4750G_final_defense.pdf` | 同一版 PPT 的 PDF 备份 |
| `demo_overlay.mp4` | 30 s 合成 Demo 录屏（test 窗口，实时 demo 覆盖层） |
| `demo_clip.mp4` | 无覆盖层的输入视频，用于现场重跑 |
| `demo_clip_index.json` | Demo 视频里 6 个窗口的受试者/标签索引 |

## 15 分钟流程

| 时间 | 页 | 内容 |
|---|---|---|
| 0:00–1:30 | 1–2 | 标题 + 99% 问题 |
| 1:30–3:30 | 3–4 | 数据/2×2 + 两种协议 |
| 3:30–7:30 | 5–7 | 主结果 / honesty gap / alert 失败 |
| 7:30–11:00 | 8–10 | 先验分组 / FiLM vs concat / 错误与校准 |
| 11:00–13:30 | 11–12 | W14 corruption / 成立与不成立 |
| 13:30–15:00 | 13–14 | 局限、下一步、结论 |

Demo 建议放在第 10 页之后或第 13 页，播 15–20 s，不要播满 30 s。

## 现场顺序

1. 先播 `demo_overlay.mp4`（兜底），说明这是 test 窗口的合成视频，不是现场摄像头。
2. 如果现场要跑，使用：

```cmd
subst X: "F:\2026-2027大三\深度学习\项目"
X:\.venv\Scripts\python.exe X:\demo\realtime_demo.py ^
  --checkpoint X:\experiments\w14\clean\checkpoints\20261203T090930595419Z_gru_prior_seed42.pt ^
  --video X:\reports\defense\demo_clip.mp4 --no-display
```

3. 现场摄像头风险：光照/角度与 UTA 差异大，模型很可能固定输出 low_vigilant/drowsy。
   不要把现场预测当成准确率演示；只说“这是完整推理链”。

## Q&A 速查

- **为什么 RF 比 CNN 强？** 冻结 ImageNet 表征 + 浅 head；线性探针也在 0.22–0.24。
- **为什么 within 99%？** 同受试者/同视频泄漏；RF 也升到 0.816。
- **H2 为什么没成立？** gate 只看先验；prior swap Δ −0.020–+0.028。
- **corruption 为什么分数上升？** 决策边界移动/去捷径，不是鲁棒性。
- **CNN 能部署吗？** 不能：alert recall 0.079–0.210，ECE 0.58–0.66。
- **温度缩放有用吗？** 校准有用（ECE→0.10–0.19），准确率不变。
- **外部验证呢？** NTHU-DDD 帧级二分类、4 人 LOSO、Kaggle 镜像；不是官方视频版。
- **为什么只有 3 seeds / 9 test subjects？** 算力/数据限制；给了 seed 点和 subject bootstrap CI。

## 备份

- W15 七页报告：`reports/w15/W15_report.pdf`
- 离线误判查看页：`reports/w15/W15_cases.html`（不需要联网）
- W13 dashboard：`reports/w13_dashboard.html`
- 最终报告源：`latex/W18_final_report.tex`
