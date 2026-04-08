# 班前会注意力检测系统 (Meeting Attention Detection System)

[中文](#中文) | [English](#english)

---

<a name="中文"></a>
## 📌 项目简介

基于YOLO姿态估计的班前会员工注意力检测系统。通过计算机视觉技术实时分析员工姿态，判断是否专注，并对疑似走神片段进行大模型审计复核。

## ✨ 核心功能

### 1. **三点姿态判定**
- 引入鼻子关键点构建鼻眼三角几何约束
- 解决侧脸姿态误判问题

### 2. **时间窗口平滑**
- 采用滑动窗口（10帧）时序融合
- 实现动态评估，提升算法鲁棒性

### 3. **遮挡处理逻辑**
- 基于关键点置信度的多级退避策略
- 增强复杂环境下的识别稳定性

### 4. **量化评分系统**
- 将二值判断升级为连续评分（0-1）
- 阈值决策机制：
  - **评分 > 0.7**: FORWARD (绿色) - 专注
  - **评分 < 0.3**: NOT FORWARD (红色) - 走神
  - **0.3 ≤ 评分 ≤ 0.7**: PENDING (黄色) - 待定（触发审计）

### 5. **大模型审计系统**
- **环形缓冲区**: 保存最近30帧
- **审计触发**: 评分在[0.3,0.7]时触发延时采集
- **异步处理**: 多线程调用大模型API进行复核

### 6. **多后端API支持**
- **云端API**: 通义千问VLM (阿里云)
- **本地API**: Ollama + Qwen3-VL:8b
- **模拟API**: 测试模式

## 🛠️ 技术栈

- **计算机视觉**: OpenCV, YOLO-Pose (Ultralytics)
- **姿态估计**: YOLOv8-Pose模型
- **大语言模型**: 通义千问VLM / Qwen3-VL
- **异步处理**: Python threading
- **视频处理**: OpenCV VideoWriter

## 📁 项目结构

```
meeting-attention-detection/
├── test/
│   ├── meeting_attention_version_2.py  # 主程序
│   ├── camera_pose.py                  # 相机姿态检测
│   ├── pose_detect.py                  # 姿态检测辅助
│   ├── test_*.py                       # 测试脚本
│   └── yolo26n-pose.pt                 # YOLO模型文件（不上传GitHub）
├── audit_videos/                       # 审计视频存储（不上传）
├── runs/                               # 训练运行记录（不上传）
├── YOLO26-Pose.docx                    # 技术文档
├── .gitignore                         # Git忽略规则
└── README.md                          # 项目说明
```

## 🚀 快速开始

### 环境要求

```bash
pip install ultralytics opencv-python numpy openai
```

### 运行程序

```bash
cd test
python meeting_attention_version_2.py
```

### 配置说明

1. **模型路径**: 修改 `meeting_attention_version_2.py` 中的模型路径
2. **视频路径**: 指定要分析的视频文件路径
3. **API选择**: 程序启动时交互式选择大模型提供者
   - 云端API: 需要 `DASHSCOPE_API_KEY` 环境变量
   - 本地Ollama: 需要安装并运行 Ollama + Qwen3-VL:8b
   - 模拟API: 测试模式，无需配置

### 环境变量

```bash
# 云端API配置（如果需要）
set DASHSCOPE_API_KEY=sk-xxx
set QWEN_MODEL_NAME=qwen-vl-plus  # 可选，默认qwen-vl-plus
```

## 🔧 自定义配置

### 1. 修改评分阈值
```python
# 在 meeting_attention_version_2.py 中修改
FORWARD_THRESHOLD = 0.7    # 专注阈值
NOT_FORWARD_THRESHOLD = 0.3 # 走神阈值
PENDING_MIN = 0.3          # 待定区间下限
PENDING_MAX = 0.7          # 待定区间上限
```

### 2. 调整时间窗口大小
```python
# 修改滑动窗口大小（默认为10帧）
history = person_histories.setdefault(person_id, deque(maxlen=10))
```

### 3. 调整审计缓冲区
```python
# 修改环形缓冲区大小（默认为30帧）
frame_buffer = deque(maxlen=30)
```

## 📊 输出结果

### 实时显示
- 每个人员的状态和评分
- 整体正视率统计
- 颜色编码：绿色(专注)、红色(走神)、黄色(待定)

### 审计报告
程序结束后生成详细审计报告：
- 触发审计的人员和评分
- 大模型复核结论
- 审计视频保存位置

### 生成文件
- `result.mp4`: 带标注的结果视频
- `audit_videos/`: 审计视频片段

## 🤝 贡献指南

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

## 📄 许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情

## 📞 联系

如有问题或建议，请提交 Issue 或通过项目讨论区联系。

---

<a name="english"></a>
# Meeting Attention Detection System

## 📌 Project Overview

A YOLO-based pose estimation system for detecting employee attention during pre-shift meetings. Uses computer vision to analyze posture in real-time, determines focus levels, and audits suspicious segments with large language models.

## ✨ Core Features

### 1. **Three-Point Pose Determination**
- Uses nose keypoint to create nose-eye triangular constraints
- Solves side-face misjudgment issues

### 2. **Time Window Smoothing**
- Sliding window (10 frames) temporal fusion
- Dynamic evaluation for improved robustness

### 3. **Occlusion Handling**
- Multi-level fallback strategy based on keypoint confidence
- Enhanced stability in complex environments

### 4. **Quantitative Scoring System**
- Binary judgment upgraded to continuous scoring (0-1)
- Threshold-based decision:
  - **Score > 0.7**: FORWARD (Green) - Focused
  - **Score < 0.3**: NOT FORWARD (Red) - Distracted
  - **0.3 ≤ Score ≤ 0.7**: PENDING (Yellow) - Pending (triggers audit)

### 5. **Large Model Audit System**
- **Ring Buffer**: Stores last 30 frames
- **Audit Trigger**: Activates when score in [0.3, 0.7]
- **Async Processing**: Multi-threaded API calls for review

### 6. **Multi-Backend API Support**
- **Cloud API**: Tongyi Qianwen VLM (Alibaba Cloud)
- **Local API**: Ollama + Qwen3-VL:8b
- **Mock API**: Testing mode

## 🛠️ Tech Stack

- **Computer Vision**: OpenCV, YOLO-Pose (Ultralytics)
- **Pose Estimation**: YOLOv8-Pose model
- **Large Language Models**: Tongyi Qianwen VLM / Qwen3-VL
- **Async Processing**: Python threading
- **Video Processing**: OpenCV VideoWriter

## 🚀 Quick Start

### Requirements

```bash
pip install ultralytics opencv-python numpy openai
```

### Run Program

```bash
cd test
python meeting_attention_version_2.py
```

### Configuration

1. **Model Path**: Modify model path in `meeting_attention_version_2.py`
2. **Video Path**: Specify video file to analyze
3. **API Selection**: Interactive provider selection at startup
   - Cloud API: Requires `DASHSCOPE_API_KEY` environment variable
   - Local Ollama: Requires Ollama + Qwen3-VL:8b installed and running
   - Mock API: Test mode, no configuration needed

### Environment Variables

```bash
# Cloud API configuration (if needed)
set DASHSCOPE_API_KEY=sk-xxx
set QWEN_MODEL_NAME=qwen-vl-plus  # Optional, default qwen-vl-plus
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.