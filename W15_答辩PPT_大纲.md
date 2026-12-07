# W15 答辩 PPT 大纲（14 页）

> 目标：15 分钟讲完 + 5 分钟 Q&A；40% 成绩。
> 主线：文献 99% 从哪来 → 我们的受控 2×2 + 双协议 → honesty gap →
> 失败模式/校准 → W14/W15 机制 → 结论与下一步。
> 原则：每页一个 message；图为主、字为辅；不要念稿。

---

## Slide 1 — Title
- 标题：Lightweight Video-Based Three-Class Fatigue Detection
- 副标题：Fusing Interpretable Facial Priors with Temporal Visual Features
- 姓名/课程/日期
- 一句话：*“Same windows, two protocols: why 99% is a protocol artifact.”*

## Slide 2 — The 99% problem
- 文献常见数字：99.63% / 99.15%（NTHU-DDD 等）
- 但这些数字多来自 subject-dependent、frame-level 协议
- 问题：同一受试者/相邻帧跨 train/test
- 图：一个示意（同一视频切到 train/test）+ 引用 [3,5,7]
- Speaker note：不是质疑文献，而是问“这个 99% 测的是什么”。

## Slide 3 — Our setup
- UTA-RLDD：60 subjects，22,553 个 5s 窗口，3 类
- 2×2：frame pooling vs causal GRU × no prior vs FiLM prior
- Frozen MobileNetV3-Small；subject-disjoint 42/9/9
- 图：Figure 1 architecture（简化版）
- Speaker note：backbone/head/配方固定，只变两个维度。

## Slide 4 — Two protocols, same windows
- subject-disjoint 42/9/9 vs within-subject 70/15/15
- 同一批窗口、同一缓存
- 图：协议示意（两条分支）
- Speaker note：H3 的核心设计。

## Slide 5 — Main result: RF beats CNN
- Table 2 简化：RF 0.453；CNN 0.232–0.268
- 一句话：冻结 ImageNet 特征 + 浅 head 在 fair protocol 下失败
- 图：Table 2 或 bar chart
- Speaker note：不是 RF 太强，是 CNN 没学到可迁移线索。

## Slide 6 — The honesty gap (hero)
- Figure 3：RF 0.453→0.816；CNN 0.232–0.268→0.997–0.998
- 一句话：*99% 不是模型能力，是协议泄漏*
- 数字标注：+0.363 / +0.730–0.765
- Speaker note：这是全文最重要的图，停 5 秒。

## Slide 7 — Failure mode: alert recall
- Figure 2 混淆矩阵：RF 45% alert vs CNN 17%
- per-class：CNN alert 0.079–0.210；RF 0.452
- 一句话：CNN 不是“分不清 drowsy”，是 alert 被中间类吞掉
- Speaker note：引出 W15 错误分析。

## Slide 8 — W15: which priors matter?
- Figure W15-1：head_pose −0.0425、mouth −0.0286、eye −0.0081
- 一句话：先验不是整体；EAR/PERCLOS 不是 subject-disjoint 的主信号
- Speaker note：H2 的“先验”要拆开讲。

## Slide 9 — W15: FiLM vs concat
- Figure W15-2：FiLM 好 clean，concat 好 blur/eye
- 一句话：两种融合 trade clean accuracy for shift robustness
- 补充：gate 是 prior-only，不能自适应；H2 用 prior-ablation 测，未获支持
- Speaker note：不要说 concat“更鲁棒”，说“更少依赖 prior-only gate”。

## Slide 10 — W15: errors and calibration
- Figure W15-4：per-subject error rate（RF vs CNN）
- Table：CNN ECE 0.58–0.66 vs RF 0.098；top-50 错误置信度 ≈1.0
- 一句话：CNN 不仅错，而且非常自信地错
- Speaker note：这是负结果的第二维度。

## Slide 11 — W14: corruption & matched augmentation（蔡）
- 5 条件 deterministic corruption；low_light 正增益、mouth 崩塌
- matched augmix 没有消除 low_light 正增益 → 不是分布不匹配
- 一句话：corruption 的“提升”是去捷径/决策重排，不是鲁棒性
- 图：蔡的 Δ 图（clean vs augmix）
- Speaker note：口径严格，禁止“鲁棒性提升”。

## Slide 12 — What survives / what doesn't
- 成立：temporal +0.018；honesty gap；RF > CNN；先验分组；校准差异
- 不成立：H2 自适应 gate；corruption 鲁棒性；CNN 可用性
- 一句话：*我们用负结果换来了可信的评估协议和诊断*
- 图：2×2 小表或结论清单

## Slide 13 — Limitations & next steps
- 9 人 test / 3 seeds；test 反复看；W15 重训 baseline 差 0.009–0.018
- randomized occluder 仍非自然遮挡
- 未做 NTHU-DDD/Grad-CAM（如砍掉）
- 下一步：外部验证、微调 backbone、quality-conditioned gate + matched training
- Demo：`demo/realtime_demo.py` 录屏；单窗口兜底
- Grad-CAM：`reports/gradcam/` 选 1 张做 backup（CAM 不聚焦眼/口）
- Speaker note：主动说局限，比被问出来好。

## Slide 14 — Conclusion
- 一句话：*Establish fair evaluation before arguing about model design.*
- 三个贡献：双协议 honesty gap；Alert 失败诊断；可复现的负结果
- 谢谢 + Q&A
- 备用：Dashboard 二维码/链接（`reports/w13_dashboard.html`）

---

## Q&A 备用页（不讲，放在最后）

1. **为什么 RF 比 CNN 强？** 线性探针同区间；冻结表征瓶颈；RF 用可解释先验。
2. **为什么 within 99%？** 同受试者/同视频泄漏；RF 也升到 0.816。
3. **H2 为什么没成立？** gate prior-only；prior_delta −0.02～+0.03。
4. **corruption 为什么有正增益？** 去捷径 + 决策边界移动；不是鲁棒性。
5. **为什么只有 3 seeds / 9 test subjects？** 算力/数据限制；给了 seed 点和
   subject bootstrap CI。
5b. **温度缩放后 CNN 能校准吗？** 能：T 16–25，ECE 0.58–0.66→0.14–0.17；
   但 accuracy 不变，RF 仍更好。
6. **能不能部署？** 不能；这是研究原型，不是医疗/驾驶安全产品。

---

## 时间分配（15 分钟）

| 页 | 时间 |
|---|---:|
| 1–2 | 1.5 min |
| 3–4 | 2 min |
| 5–7 | 4 min |
| 8–10 | 3.5 min |
| 11–12 | 2.5 min |
| 13–14 | 1.5 min |

## 视觉规范

- 白底、深色字；主色 #0072B2，强调 #D55E00。
- 每页不超过 6 行字；图注写在图下，不念。
- 图用 `figures/w15/*.pdf` 或 W13 `figures/Figure*.pdf`。
- 动画：只做“逐步出现”3 处（Slide 6 gap、Slide 8 bars、Slide 10 ECE）。
