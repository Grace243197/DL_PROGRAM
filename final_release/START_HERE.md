# SET4750G 课程项目交付说明

请以 final_release/SET4750G_Final.pdf 为最终报告。第 1–26 页保留原始研究，第 27–29 页补充 V2、V3、V4。latex 下为原稿及源码，原 README 中的页数与早期进度描述以此次交付说明为准。

答辩使用 reports/defense/SET4750G_final_defense.pptx 和同版 PDF。按 final_release/Defense_15min.md 讲述并切换到报告附录。备用视频 reports/defense/demo_overlay.mp4 展示原版，只供本课程内部使用。没有新增摄像头采集。

## 计划书核对

| 承诺 | 证据与状态 |
|---|---|
| W8–W13 受试者隔离、五模型、两种划分、三种子、置信区间与中期报告 | 已完成主比较。见 splits、experiments/main、experiments/within、latex/W13_midterm_report.pdf 和最终报告。 |
| W14–W15 退化、增强、机制、融合消融与错误分析 | 已完成主对照。补充重新检测覆盖 81 个已裁剪窗口和 192 张外部图片，未重新处理全部原始视频。见 v4/README.md。 |
| W16 迁移、解释与效率 | 已完成 Grad-CAM、计时、峰值显存、文献对照及 NTHU 图片直接迁移。官方视频版和对应标签未取得，未完成视频级迁移。 |
| 误报率与校准 | W16 校准及 v4/operating_points.csv。验证集选阈值，测试集不调阈值。神经网络补测使用 W14 clean 复训权重。 |
| 方法调整 | 使用有效帧掩码和质量门槛，未训练可学习缺失向量。5 秒采样闭眼比例不等于标准 PERCLOS。退化算子等差异详见 v4/README.md。 |
| W17–W18 展示与复现 | 原版实时程序、演示视频、报告、讲稿、配置及代码已备。现场联调、正式答辩和课程平台提交不在此包的验收范围。 |

## 复核方式

解压后在根目录用装有 numpy、pandas 和 scikit-learn 的 Python 执行以下命令。哈希按交付包中的字节计算，请在修改文件前运行。

~~~text
python final_release/verify.py
~~~

该命令检查交付文件和原始研究的主要数字，重算 V3 各折与 V4 报警指标。复核无需训练权重。完整重训另需项目依赖、按许可取得的数据和本机生成的缓存。包内不分发原始数据集、训练权重、个人环境或凭证。V2 至 V4 各自的 README 记录了复现过程。主文原始五模型的三种子均值、V3 单种子树模型的折外分数与图片二分类分数不可直接混用。
