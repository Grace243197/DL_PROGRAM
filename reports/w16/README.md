# W16 实验复核与复现

[三页报告](W16_report.pdf) · [离线网页版](W16_report.html) · [NTHU 数据交接](NTHU.md)

三页简报记录本机实验，早于队友的 NTHU 帧级探针。[最终报告](../../latex/W18_final_report.pdf)与[本次复核记录](../../docs/02_周报与交接/W16_效率与外部验证/W16_交付说明_20261212.md)已纳入双方结果。

## 验收进度

| 工作 | 状态与结论 | 核查入口 |
|---|---|---|
| NTHU-DDD 二分类 | 已完成[4 人帧级探针](../../docs/02_周报与交接/W16_效率与外部验证/W16_外部验证_20261212.md)，合并预测的 Macro-F1 为 0.481。官方视频和逐帧标注仍缺 | [数据要求](NTHU.md) · [内部对照](tables/uta_binary_summary.csv) · [逐种子结果](tables/uta_binary_seeds.csv) |
| UTA 60 折 LOSO 内部检查 | RF-Prior 0.451、视觉线性探针 0.326；逐人 SD 0.15–0.17；不是外部验证 | [W16_UTA_LOSO_20261215.md](../../docs/02_周报与交接/W16_效率与外部验证/W16_UTA_LOSO_20261215.md) · [逐人结果](../../experiments/w16/loso/uta_loso_per_subject.csv) · [图](../../figures/w16/FigureW16_6_uta_loso.pdf) |
| 参数、吞吐量与延迟 | 四组正式权重均已加载。RTX 4060 Laptop 模型前向 4.12–5.73 ms，CPU 18.65–20.55 ms。未测摄像头端到端帧率 | [计时汇总](tables/timing.csv) · [1,296 次记录](tables/latency_trials.csv) · [设备与权重](tables/timing_meta.json) · [单独重跑关键点](tables/landmark_replay.csv) |
| Grad-CAM | 27 个窗口 × 3 个种子，每窗 16 张 5×5 热图。81 组结果通过预测一致性检查 | [逐窗记录](tables/cam_windows.csv) · [聚合热图](../../figures/w16/W16_cam_grid.pdf) · [遮挡对照](../../figures/w16/W16_mask_controls.pdf) |
| 遮挡复核 | 眼部平均额外降幅 +3.19 个百分点，嘴部 −7.43 个百分点。均未表现出稳定的跨人方向 | [972 次遮挡](tables/mask_trials.csv) · [逐窗配对](tables/mask_pairs.csv) · [按人汇总](tables/mask_subjects.csv) |

## 如何解释

**标签。** 低警觉并入清醒、并入困倦时，RF 的 Macro-F1 分别为 0.6042、0.5569。补充的两端对照只保留清醒和困倦，得分为 0.6098。冻结视觉特征的逻辑回归分别为 0.4876、0.4506、0.4425。标准化、缺失值填补均限训练集，固定决策阈值 0.5。RF 使用种子 42、43、44，逻辑回归采用确定性求解。受试者重采样区间只针对固定拟合的测试表现。

**计时。** 在同一设备内对相同的首个合格窗口计时。模型前向使用设备上已准备好的张量。回放包含读取压缩 NPZ、BGR 转 RGB、归一化、按需汇总先验、传输及输出回传。`sampled_frames_s` 等于每秒窗口数乘 16，只代表离线采样帧吞吐量。再次运行 MediaPipe 使用已裁剪的测试帧，平均 94.73 ms，不可直接加到回放耗时推算原视频延迟。

**解释性。** GRU 加先验以预测类别的 logit 为目标，梯度从最后的 5×5 空间特征反传，16 帧共用窗口归一化尺度。GPU 上关闭 cuDNN 反传时曾观察到约 0.00041 的概率偏差，超出设定容差 0.0001。正式复核在 CPU 评估模式进行，81 组与常规前向的最大概率差均为 0。每段视频仅取首个合格窗口，禁止据此重估完整测试集的准确率。

**对照。** 原来 6 个窗口的分差定义为原始概率减遮挡后概率。负数意味着原目标概率上升。原脚本对照只遮一只眼大小的区域，新版分别对两眼和嘴部做等像素平移，保留 930 或 1,077 个遮挡像素，单窗五个随机对照。三个种子、三个状态先在同一人内汇总，受试者数量仍为 9。

## 本地复现

只重绘本批次图表和离线网页无需人脸、原视频或检查点。PDF 由网页按 A4、100% 缩放、无页眉页脚打印，保留背景色。报告文字对应本批次数据。

```powershell
python scripts/w16_report.py
python -m pytest -q -p no:cacheprovider
```

下列命令需要本地 UTA 清单、窗口、冻结特征与正式检查点。为保留基准表，复跑时指定单独目录。计时会随设备和负载波动。CPU 为 Ryzen 7 8845H，GPU 为 RTX 4060 Laptop，Python 3.10.22，PyTorch 2.14.1+cu126，scikit-learn 1.7.2。

```powershell
python scripts/w16_binary.py --output-dir experiments/w16/recheck/tables
python scripts/w16_timing.py --devices cuda cpu --output-dir experiments/w16/recheck/tables
python scripts/w16_cam.py --device cpu --local-overlays --out experiments/w16/recheck/tables
```

含原始人脸的叠加示例仅在本机生成。本次热图实验只提交聚合图、数组、数值记录及代码。队友原有答辩演示片段单独保存在 reports/defense/。
