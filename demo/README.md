# Demo

> **研究原型，不是医疗或驾驶安全产品。** 输出只用于课程演示。

## 1. 单窗口推理

```bash
python demo/predict_window.py \
  --checkpoint experiments/w14/clean/checkpoints/<run>.pt \
  --npz data/windows/test/01/0/<video>/w000000.npz
```

输出：

```
top-1: low_vigilant (0.794)
  alert         0.0010
  low_vigilant  0.7936
  drowsy        0.2053
```

说明：

- checkpoint 可以是 `frame` / `frame_prior` / `gru` / `gru_prior` 任一；
  脚本会从 checkpoint 读 `cell` 和归一化参数。
- npz 必须是 `features/windows.csv` 里接受的窗口（这样才能拿到 34 维 priors
  和 valid_mask）。
- 脚本内部用 ImageNet MobileNetV3-Small 提特征，再走 head；与训练时的
  frozen cache 一致。

## 2. 实时 Demo（已实现）

```bash
# 摄像头
python demo/realtime_demo.py --checkpoint <ckpt> --camera 0

# 视频文件（答辩录屏/无摄像头环境）
python demo/realtime_demo.py --checkpoint <ckpt> --video sample.mp4 --no-display
```

流程：OpenCV 帧 → MediaPipe FaceMesh → 160×160 对齐裁剪 → 5 秒内 16 个样本
→ 34 维 priors → MobileNetV3 → head → 三类概率。`--no-display` 只打印最后
概率，适合录屏/CI。

### Windows 中文路径坑（重要）

MediaPipe 在含中文的路径下会报：

```
FileNotFoundError: ...mediapipe/modules/face_landmark/face_landmark_front_cpu.binarypb
```

文件其实存在，是 C++ 打不开中文路径。用 ASCII 盘符映射绕过：

```cmd
subst X: "F:\2026-2027大三\深度学习\项目"
X:\.venv\Scripts\python.exe X:\demo\realtime_demo.py ^
  --checkpoint X:\experiments\...\ckpt.pt --video sample.mp4 --no-display
```

本机已用该方式在合成视频上跑通（160 帧，1.2 s，输出三类概率）。

## 3. 现场摄像头版（建议方案）

如果答辩要现场演示，建议：

1. OpenCV 读摄像头 → MediaPipe FaceDetection/FaceMesh；
2. 按训练时的 crop/align 逻辑裁成 160×160；
3. 5 秒滑窗、16 帧采样；
4. 用 `src/data/facial_features.py` 算 34 维 priors；
5. 调用 `demo/predict_window.py` 里的同一套 `backbone + model`；
6. 屏幕显示三类概率 + EAR/MAR + “非医疗/驾驶安全产品”。

风险：现场摄像头的光照/角度与 UTA-RLDD 差异大，模型很可能输出
low_vigilant/drowsy 的固定类。建议**录屏兜底**：提前用一段测试视频跑完整
pipeline，答辩时播放；现场只做“单窗口推理”的轻量演示。

## 4. 文件

| 文件 | 作用 |
|---|---|
| `demo/predict_window.py` | 单窗口推理 CLI |
| `demo/realtime_demo.py` | 摄像头/视频实时 Demo（MediaPipe + 5s 窗口） |
| `demo/README.md` | 本文件 |
