视频高光剪辑推理工程。

- FFprobe 读取视频流、音频流、FPS、时间基、尺寸、旋转和时长；
- PySceneDetect `ContentDetector` 完成硬切镜头检测，可选 `ThresholdDetector` 检测渐变；
- OpenCV 顺序解码并按时间戳完成 2 FPS 粗采样；
- 建立抽样帧、原始帧、时间戳和镜头编号映射；
- 按 24 秒窗口、25% 重叠和镜头边界规划 Stage 2 分析片段；
- FFmpeg 保留 16 kHz 连续音轨，生成基础声学特征、事件和时间线；
- 调用qwen3.5-4b大模型生成粗高光候选、细化帧级边界，使用SAM2+Grounding DINO完成主体跟踪与平滑构图；
- 每个视频独立持久化、异常隔离，并支持恢复运行。