# Video Highlight Pipeline V2

视频高光剪辑推理工程。目前已完成 Stage 1、2、3、3.5、4、5：

- FFprobe 读取视频流、音频流、FPS、时间基、尺寸、旋转和时长；
- PySceneDetect `ContentDetector` 完成硬切镜头检测，可选 `ThresholdDetector` 检测渐变；
- OpenCV 顺序解码并按时间戳完成 2 FPS 粗采样；
- 建立抽样帧、原始帧、时间戳和镜头编号映射；
- 按 24 秒窗口、25% 重叠和镜头边界规划 Stage 2 分析片段；
- FFmpeg 保留 16 kHz 连续音轨，生成基础声学特征、事件和时间线；
- 生成粗高光候选、细化帧级边界，并完成主体跟踪与平滑构图；
- 按原始索引顺序生成和严格校验最终比赛提交 JSONL；
- 每个视频独立持久化、异常隔离，并支持恢复运行。

## 数据位置

原始数据默认位于代码目录之外：

```text
F:/datasets/video-clip/
├─ test_index.json
└─ video/
   ├─ 0.mp4
   └─ ...
```

代码只读取该目录，不复制或修改原始视频。默认路径定义在 `configs/paths.yaml`。

## 环境

```powershell
conda activate video-clip
python -m pip install "scenedetect==0.7.1" "PyYAML==6.0.3"
```

也可以使用 `environment.yml` 更新环境。Stage 1 依赖 FFmpeg/FFprobe 可执行文件在 PATH 中可用。

Grounding DINO + SAM2 后端还需要 GPU 版 PyTorch、官方 SAM2 包和可选依赖：

```powershell
python -m pip install -e ".[grounded-sam2]"
```

SAM2 权重放在 `model_store/sam2/`；将 Hugging Face
`IDEA-Research/grounding-dino-tiny` 的完整模型目录放在
`model_store/grounding-dino-tiny/`。默认配置禁止运行时联网下载。

Stage 4 的 SAM2 后端在单视频处理范围内共享一个顺序解码器，各高光区间及镜头子段
按原始绝对帧号读取；倒序请求或解码失败后的重试会重新从头解码，不使用近似 seek。
每个镜头子段只在内存中保留原参数编码的 JPEG，Grounding 和可视化按需解码；SAM2
通过一个首帧 JPEG 完成官方 `init_state` 初始化，之后按需读取内存帧并缓存最近两个
预处理张量。因此每段仅写一个初始化 JPEG，不再将整段帧写盘后重新加载。
JPEG 编码参数、PIL 缩放/归一化、原始帧号、镜头边界和模型配置沿用原路径。
逐视频 `_SUCCESS.json` 的 `decode_stats` 记录 capture 打开次数、前缀跳帧数、读取帧数、
JPEG 编码帧数与初始化 JPEG 写入数，便于核对解码工作量。

## PTS 时间轴与旧产物重跑

Stage 1 用 FFprobe 读取每一帧的 `best_effort_timestamp_time`，将首帧时刻归零，
保存为 `frame_timeline.npz`。`boundaries_sec` 包含 N 个原帧起点和一个末帧结束边界；
`origin_sec` 保存源视频首帧原始 PTS。元数据中的帧数和时长也由该表确定。

- 镜头仍按检测出的原帧号切分，镜头秒数通过 PTS 表读取。
- Stage 3 的开始秒数映射到包含该时刻的帧，结束秒数映射到下一边界，保持半开区间。
- Stage 3.5 按真实时间间隔选帧，观察时间为原帧 PTS。
- Stage 4 按真实时间插值构图中心；EMA 和运动限速按实际帧间时长缩放。
- 调试视频默认按真实间隔播放；Stage 3.5 的显式 `--preview-fps` 仍允许改变播放速度。
- Stage 2 默认直传 JPEG 视频帧序列及原 PTS，不再合成 MP4 或重复采样，详见视频传输模式。

原视频定位不再使用 `秒数 * 平均 FPS` 或 `帧号 / 平均 FPS`。需要精确取帧的 OpenCV
路径改为从头计数解码，避免 VFR 后端按平均 FPS seek；长视频的候选取帧可能因此更慢。
PTS 缺失、非递增、越界或解码帧数不一致时会报错。

旧产物缺少时间表或 `timebase_version=pts.v1` 时会明确拒绝继续消费/恢复。
手动重跑应沿用原来的配置和参数，按 **Stage 1 → 2 → 3 → 3.5 → 4 → 5** 顺序执行，
对已有输出目录使用 `--overwrite`。不能通过 `--resume` 把旧时间轴升级为 PTS；
也可以选择新的 run-id，从头生成整批产物。Stage 5 仅重新导出结果。

代码回归检查（仅使用临时合成视频，不运行模型推理）：

```powershell
python -m unittest discover -s tests -p 'test*.py' -q
```

## 运行 Stage 1

先处理一个视频：

```powershell
python scripts/run_stage1.py --run-id smoke --video-id 0 --strict
```

处理索引中的全部视频：

```powershell
python scripts/run_stage1.py --run-id baseline_stage1
```

断点续跑：

```powershell
python scripts/run_stage1.py --run-id baseline_stage1 --resume
```

输出位于 `runs/<run-id>/stage1/`。每个视频目录包含：

```text
metadata.json
frame_timeline.npz
scenes.jsonl
segments.jsonl
sample_map.jsonl
coarse_frames/*.jpg
audio.wav
audio_features.npz
audio_events.jsonl
audio_timeline.jsonl
asr.jsonl
audio_status.json
_SUCCESS.json
```

当前 ASR 后端默认禁用，`asr.jsonl` 为空；这避免在没有明确 ASR 模型时伪造语音结果。连续音频和声学时间线均已保留，后续可接入本地 ASR。

## Stage 2：Qwen3.5-4B 粗高光候选

Stage 2 通过已经部署好的 vLLM OpenAI 兼容接口调用
`QuantTrio/Qwen3.5-4B-AWQ`，项目中不包含模型加载或 vLLM 部署代码。
服务地址、模型名、API Key、超时、生成参数和视频传输模式均位于
`configs/stage2/qwen3_5_4b.yaml`。
`runtime.video_workers` 控制视频级并发，默认值为 2；同一视频内的分析片段仍按顺序
请求，视频临时目录相互隔离，批次清单由主线程按输入顺序统一写入。

当前默认服务配置为：

```text
base_url: http://172.25.254.120:8000/v1
model: QuantTrio/Qwen3.5-4B-AWQ
api_key: EMPTY
```

运行时必须明确指定某次 Stage 1 产物：

```powershell
python scripts/run_stage2.py `
  --stage1-dir runs/baseline_stage1/stage1 `
  --run-id baseline_stage2 `
  --strict
```

可通过命令行临时覆盖部署位置和模型名称：

```powershell
python scripts/run_stage2.py `
  --stage1-dir runs/baseline_stage1/stage1 `
  --base-url http://127.0.0.1:8000/v1 `
  --model QuantTrio/Qwen3.5-4B-AWQ
```

### 视频传输模式

默认 `jpeg_sequence` 模式读取 Stage 1 的 JPEG 原字节，逐张以
`data:video/jpeg;base64,<JPEG1>,<JPEG2>,...` 发送，不再编码/解码 MP4。
当前服务端版本为 vLLM 0.28.0，其 [JPEG 序列加载实现](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/multimodal/media/video.py)
支持通过 `media_io_kwargs.video` 传入时间元数据。
`num_frames=-1` 使其读取全部已选图片，避免默认 32 帧上限截掉尾部。
加载器及 HF 处理器的 `do_sample_frames` 均为 `false`。

为了保持非均匀 PTS，传入 `frames_indices=round(窗口相对 PTS * 1000000)`，
元数据 `fps=1000000`，使 Qwen 的 `frames_indices / fps` 换算出真实秒数。
这里的 FPS 是**虚拟时间刻度**，不是实际采样率；不会生成百万帧。
`total_num_frames` 是相应虚拟时间轴长度，`duration` 为原窗口时长。
请求描述记录实际图片数、sample_id、PTS、时间刻度及有效请求参数。

`context.max_frames=64` 仍在客户端控制视觉规模：超过上限的窗口先均匀选 64 张，
再逐张直传这 64 张，不因窗口较长而压缩时间，也不再次丢帧。
JPEG Base64 请求体通常大于 MP4；`max_payload_mib` 会检查实际载荷大小。

```yaml
video_input:
  mode: jpeg_sequence
```

`data_url` 是显式选择的 MP4 兼容模式，按原 PTS 映射到恒定帧率网格。
若该网格会遗漏任何已选图片，会报错并建议使用 `jpeg_sequence`；仍可能出现填充重复帧。
MP4 需要服务端解码，无法保证其加载器保留全部帧，正式运行建议使用默认 JPEG 模式。
源视频定位始终使用原始 PTS 表，Stage 3.5/4 调试视频仍按真实间隔编码。

`url` 模式不在客户端读取或编码媒体，只向 vLLM 发送 URL：

```yaml
video_input:
  mode: url
  url_template: "http://media-server/video/{video_id}?start={start_ms}&end={end_ms}"
```

URL 模板支持 `video_id`、`segment_id`、`start_sec`、`end_sec`、`start_ms`、
`end_ms` 和 `source_name`。推荐 URL 本身返回对应片段。若 URL 指向完整视频，
只有在当前 vLLM 媒体解析器明确支持时，才应开启 `include_time_range_fields`。

请求适配器强制关闭 HF 再次采样。JPEG 模式自动移除 HF 的 `fps`/`num_frames`
采样参数，以载荷携带的时间元数据为准；保留其他配置。
旧 MP4 的重复采样可能出现“实际数组 31 帧、元数据原帧数 32”的索引越界。
`last_request_descriptor.json` 在发起 HTTP 前保存实际参数，报错后也可检查。
截断或空正文响应会在抛错前强制保存到 `raw_responses.jsonl`，并在
`failed_responses/segment_<编号>_attempt_<次数>.json` 保存对应请求和全部返回数据，
包含 `text`、`reasoning`、`finish_reason`、`usage` 和 SDK 返回的完整 `raw_response`。
这保存的是服务已经返回的所有内容，不能恢复达到输出上限后尚未生成的部分。
细边界单帧截断响应保存在该帧的 `samples[].response` 中。正常响应也在解析前按日志配置落盘，解析失败不会丢失已收到的正文。

Stage 2 成功标记及临时目录记录 `transport_version`，`--resume` 会拒绝复用旧传输结果。
已经按 PTS 修正重跑的 Stage 1 可继续使用；手动以 `--overwrite` 重跑 Stage 2 及后续阶段。

Stage 2 每个视频输出：

```text
requests.jsonl
raw_responses.jsonl
analyses_segment_results.jsonl
candidates.jsonl
subject_hints.jsonl
boundary_refinements.jsonl  # 启用细化且有通过评分的候选时生成
_SUCCESS.json
```

Stage 2 只输出主体文本 `subject`，不输出 `subject_point`。低帧率粗采样上的
点定位误差较大，空间点提示将由后续 Stage 3.5 在帧级高光区间确定后单独生成。

事件表可通过 `event_selection.coordinate_system: offset_seconds` 试验窗口内秒数定位，
默认仍为 `sample_index`。秒数模式仅支持携带窗口内 PTS 的 `jpeg_sequence`，使用
`event_catalog_prompts.yaml` 中的 `catalog_seconds_*` 提示词；模型输出
`start_offset_sec/peak_offset_sec/end_offset_sec`，直接对应视频的 seconds 标签。
程序按真实采样 PTS 向前查找起点、向后查找终点、在区间内选最近峰值图，再复用
原有包含末帧的编号解析。超出窗口、非有限数及逆序直接拒绝，不猜测编号或静默乘二。
窗口边缘限定到现有采样图；模型原秒数保存在事件的 `model_offsets_sec`，便于审计。
这只是可选定位协议，不调整抽帧、评分、合并或边界细化。20261019 的六视频集群对照
中，冻结视觉参考的最终区间宏平均 F1 为 68.25% → 81.59%（3升3降）；尚未验证426视频
或官方得分，默认不启用。结果位于工作区 `output/stage2_event_seconds_cluster_ab_20261019`。

随后使用1016报告中区间F1低于50%的71个视频，在集群完成当前秒数方案与1016保存结果的
对比：宏平均F1为32.71% → 53.62%，62升、7降、2持平。参考来自助理逐画面分析，
并非官方真值；这也不是仅改变坐标字段的消融实验。仅324因输出截断临时将输出预算
从4096提高至8192，其他70个结果未改；该预算例外没有写入默认配置。
结果位于工作区 `output/stage2_low_f1_seconds_cluster_20261019`。

可选的事件表模式保留原抽帧、窗口、生成预算、评分及边界细化配置。在独立配置中
增加 `event_selection: {mode: local}`，并通过
`--prompts configs/stage2/event_catalog_prompts.yaml` 指定事件提示词，即可让一次视觉
请求同时输出完整事件表和局部推荐。将模式改为 `global_text` 时，再用一次纯文本
请求从全视频事件表选择已有事件 ID；复选不会修改视觉阶段的边界、分数和理由。
未配置该项或使用 `disabled` 时仍走原流程及原提示词。

事件模式额外保存 `event_catalogs.jsonl`（包括未推荐事件及实际 PTS 映射）和
`event_selection.json`。纯文本模式还保存 `global_selection_request.json`、
`global_selection_raw_responses.jsonl` 和 `global_selection.json`。所有编号必须属于
实际输入图，满足起点 ≤ 证据图 ≤ 终点；这只保证编号合法，画面语义是否匹配仍需评估。
不同模式需使用独立输出目录，旧成功结果不能当作新模式缓存复用。

模型仅返回本次输入图的局部序号 `start_index/end_index`（每次从 0 开始，
终点包含该图），不再要求模型输出证据数组。提示词不再列出源帧号
或全局 sample_id。程序按实际发送顺序查表恢复源帧号和 sample_id，再使用
Stage 1 的真实 PTS，以 `PTS[源起点帧]` 和 `PTS[源终点帧 + 1]` 生成半开秒区间。
请求日志中的 `input_index_map` 保留完整映射；下游的时间、主体与证据字段不变。
内部 `evidence_sample_ids` 由程序取起止序号对应的 sample_id 并去重，最多两个；
`evidence_source=boundary_samples` 标明它们来自区间边界，而非模型额外选择的证据。

默认对每个通过原评分的候选，在起止边界各自的 `[-1,+1]` 秒范围按 8 FPS
采样，每次只发送一张采样图，逐张串行调用模型。模型只根据已有 `subject/reason`
返回 `{"keep":true/false/null}`，不返回序号或时间。程序汇总为 `keep_indices`，
程序先去噪：存在至少两张的连续保留段时删除孤立保留点，再基于同一份结果填补
左右均保留的单帧空洞；最后选择最长连续段，同长度按该端边界的 PTS 距离粗边界
最近优先，再以最早序号打破平局。起点取选中段第一张、终点取最后一张，再通过源帧与 PTS 确定细边界。
无保留帧、任一帧不确定或响应无效、或边界交叉时
保留粗边界；不追加语义审查或重复追问。`boundary_refinement.enabled=false`
可仅验证粗选帧编号。精确 PTS 映射不代表 8 FPS 观察具备逐源帧识别精度。
起点采样依据该帧起始 PTS，终点采样依据该帧的下一帧 PTS（排除式结束时间），
两者都在粗边界的 ±1 秒内；上限附近使用最后一个合法的源帧边界，不额外放宽半径或裁成非 PTS 秒数。

之后仍使用原有扩展、最短时长过滤和重叠合并规则生成稳定的 `candidate_id`；
评分、主体和下游输出契约不变。新增采样图默认仅在内存中使用，边界日志保存源视频、
帧号、PTS 和选择结果，不保存 Base64。调试时设置 `boundary_refinement.save_frames: true`，
会把实际送入模型的全部细边界采样 JPEG 保存到单视频目录的
`boundary_frames/<原始候选ID>/start/` 和 `end/`，文件名包含局部序号和源帧号。
`boundary_refinements.jsonl` 的每个 `samples` 项保存相对 `image_path`、PTS 和
`kept`：`true` 为模型保留，`false` 为模型舍弃，`null` 为不确定或响应无效；
边界最终是否采用仍以对应的 `status` 为准。图片在调用前写入，模型报错也可查看。
每张图的原始响应与错误记录在对应 `samples` 项中；不会把其他采样图或上次对话传入单帧请求。
`kept/raw_kept` 保留原始判断，`filtered_kept` 是去噪后的判断，`selected` 标记是否
属于最终选中段。每端还记录 `raw_keep_indices`、`filtered_keep_indices`、最终
`keep_indices`，以及 `denoise` 中删除的孤立点、填补的空洞和选中段；有 null 或请求失败时不去噪，沿用回退规则。
默认 `save_frames: false` 不生成图片目录；改变该配置时应使用新输出目录。
细边界默认 `boundary_refinement.enable_thinking: false`，仅覆盖细化请求并去掉
该请求的思考预算；粗选仍遵循 `generation.extra_body.chat_template_kwargs`。
`--resume` 会核对边界版本与配置，
拒绝混用旧的秒数预测结果或不同配置的结果。

## Stage 3：高光候选帧级边界定位

Stage 3 读取同批次的 Stage 1 元数据和 Stage 2 候选。默认只对候选区间进行
10 FPS 精解码，提取运动、直方图变化、清晰度、亮度、音频、镜头边界和
Stage 2 粗分数，通过无训练规则后端保守细化边界，并映射成原始视频的左闭
右开帧区间 `[start_frame, end_frame)`。

正常运行：

```powershell
python scripts/run_stage3.py `
  --stage1-dir runs/full/stage1 `
  --stage2-dir runs/full/stage2 `
  --run-id full_stage3 `
  --strict
```

完全跳过 Stage 3 处理，只把 Stage 2 秒区间映射并封装为合法 Stage 3 输出：

```powershell
python scripts/run_stage3.py `
  --stage1-dir runs/full/stage1 `
  --stage2-dir runs/full/stage2 `
  --run-id full_stage3_passthrough `
  --skip-processing `
  --strict
```

`--skip-processing`（别名 `--passthrough`）不会打开或解码源视频，不提取特征，
也不会执行边界细化、无高光门控或区间合并。Stage 2 的 `start_sec/end_sec`
保持原值，只进行 Stage 4 所需的确定性帧号映射。

每个视频输出：

```text
refined_intervals.jsonl
diagnostics.jsonl
_SUCCESS.json
```

Stage 3 只负责时间边界和主体语义透传，`refined_intervals.jsonl` 不包含
`subject_point`；即使读取旧版 Stage 2 产物中的同名字段也会主动丢弃。

## Stage 3.5：逐采样帧多主体观察

Stage 3.5 读取 Stage 3 最终高光区间，并从 Stage 1 读取源视频路径、完整 PTS 时间表和
总帧数。它不会复用 Stage 1 的粗采样帧，而是在每个 `[start_frame,end_frame)`
内默认按 2 FPS 即时解码原视频，并逐帧向 Qwen 发送 JPEG。提示只传入 Stage 3 的
`subject`、`reason` 和目标画幅比例。模型侧响应被压缩为单个 JSON 对象：
`crop_anchor`、`targets[{grounding_phrase, point, primary}]` 和一句 `reason`；
坐标均使用 0..1000 的整数。单帧根对象和最多 4 个目标可显著降低小模型复制数组项或
持续复读的概率。

`runtime.video_workers` 控制视频级并发，默认值为 4；单个视频内部仍逐帧串行请求，
因此不会改变观察时间顺序或现有视频级断点恢复语义。

解析器会把该精简响应展开为现有 `stage3.5.v3` 持久化契约：本地生成 `target_id`，
把 `point` 映射为 `subject_point/focus_point`，派生 `group_mode`、
`composition_mode`、`primary_target_ids`、`grounding_phrases`、角色、重要度、
置信度和可见性，并在代码中按源尺寸及目标比例合法化 `crop_anchor`，得到
`recommended_crop_center`。因此 Stage 4 的输入字段保持不变。`subject` 决定谁是
叙事主主体，不能简单按检测框或 Mask 面积选择。

```powershell
python scripts/run_stage3_5.py `
  --stage1-dir runs/full/stage1 `
  --stage3-dir runs/full/stage3 `
  --output-dir runs/full/stage3_5 `
  --strict
```

跳过全部解码和模型调用、但生成相同采样时间轴和空目标契约：

```powershell
python scripts/run_stage3_5.py `
  --stage1-dir runs/full/stage1 `
  --stage3-dir runs/full/stage3 `
  --output-dir runs/full/stage3_5_passthrough `
  --skip-processing `
  --strict
```

每个视频输出 `enriched_intervals.jsonl`、`subject_observations.jsonl`、
`requests.jsonl`、`raw_responses.jsonl`、`diagnostics.jsonl` 和 `_SUCCESS.json`。
请求日志只保存帧号时间线和 JPEG 总字节数，不保存 Base64 图像本体。

### 可视化 Stage 3.5 Qwen 观察与推荐构图

独立可视化模块只读取 Stage 1 和 Stage 3.5 已完成产物，不会修改上游结果。它会在
每个 Qwen 采样对应的原始视频帧上绘制主体整体中心 `S#`、构图焦点 `F#`、紫色推荐
裁剪中心 `R` 及目标比例裁剪框。完整坐标、主次关系、置信度、合法中心范围、相邻帧
推荐中心位移和两阶段 reason 放在右侧证据栏，避免遮挡主体：

```powershell
python scripts/visualize_stage3_5.py `
  --stage1-dir runs/full/stage1 `
  --stage3-5-dir runs/full/stage3_5_grounding `
  --output-dir runs/smoke/visualizations/stage3_5 `
  --video-id 35 `
  --write-video `
  --strict
```

默认输出逐采样帧 JPG；`--write-video` 会为每个高光区间额外生成
`qwen_composition.mp4`。使用 `--no-images --write-video` 可只保留视频。每个视频的
`manifest.json` 还会记录推荐中心为空、精确等于 `[0.5,0.5]`、平均/最大相邻位移、
目标数量变化和 primary ID 变化次数。样式可在 `configs/visualization/stage3_5.yaml`
调整；默认不绘制容易与推荐中心混淆的多主体范围，可用 `--draw-group-span` 临时开启。
解码器支持与 Stage 3.5 相同的 `auto`、`opencv` 和 `ffmpeg` 模式。

若视频携带不完整或异常的色彩元数据（例如视频 97 的 `trc=log316`，但
`colorspace/primaries=unknown`），新版 FFmpeg/swscale 可能拒绝直接转换 BGR。
`sampling.decoder: auto` 会在 OpenCV 解码失败后自动使用 FFmpeg 内存管道，并在
颜色转换前将该异常描述覆盖为 BT.709；整个回退过程同样不会持久化采样帧。排查时
也可以临时设置 `sampling.decoder: ffmpeg` 强制验证该路径。
命令行对应参数为 `--decoder ffmpeg`。

未来获得训练好的 TorchScript TCN 权重后，可用 `--backend tcn --checkpoint ...`
切换到模型推理；默认规则后端不依赖 PyTorch，也不包含训练代码。

## Stage 4：主体构图与轨迹优化

Stage 4 以 Stage 3.5 的 `enriched_intervals.jsonl` 和 `subject_observations.jsonl`
作为高光区间、主体语义、Grounding 短语和逐采样帧多主体点的唯一上游契约；仍可
读取旧版 `subject_points.jsonl` 并自动适配为单目标观察。它只从 Stage 1 读取源视频
路径、完整 PTS 时间表、原始尺寸、`targetRatioWH` 和镜头边界；不会直接读取 Stage 2 或 Stage 3。

默认配置使用 Grounding DINO + SAM2：每个镜头起点和 Stage 3.5 锚点先执行开放词汇
检测，多个 Qwen 点分别认领检测框；检测框与上一窗口对象框进行空间关联并复用稳定
`obj_id`，每个对象分别注册给 SAM2。传播阶段只合并当前窗口活跃对象的 Mask，生成
覆盖全部主体的逐帧并集框。Grounding 失败时使用每个 Qwen 点的合成框继续启动 SAM2，
SAM2 窗口失败时才回退到多点包围框插值。

Qwen 的单帧目标数量和提示词可能短暂波动，因此 Stage 4 不再把当前观察直接视为完整
对象集合：Grounding 会合并最近若干锚点的历史短语继续检测旧主体；与历史框匹配的
检测即使不靠近本帧 Qwen 点也可保留。Grounding 仍短暂漏检时，对象在配置的
`object_keepalive_anchors` 内继续复用原 `obj_id` 和最近 SAM2 框，不会立即退出 Mask
并集；历史框按 ID 增量更新，只有超过宽限期才显式过期。该记忆在镜头切换时清空。

在每个锚点，Stage 4 还会把 Qwen 的局部 `target_id` 和主次角色映射到已经稳定的
SAM2 `obj_id`。主主体变化采用迟滞策略：候选主主体需连续
`primary_switch_confirm_anchors` 个锚点成立后才切换；旧主主体已过期时立即切换。
因此单帧漏点、目标数变化或临时角色误判不会直接造成裁剪中心跳变。Qwen 的
`focus_point` 会转换成对象框内相对位置，并随 SAM2 当前帧 Mask 框传播。

SAM2 的逐帧联合 Mask 和各对象 Mask 会压缩为空间面积密度图并交给构图规划，不再只
使用 Mask 最大外接框的几何中心。每个合法尺度都会补充 Mask 覆盖较高的目标比例候选，
并强制加入主主体 `focus_point`、主主体 Mask 质心及多主主体组合中心；该规则对
`fixed_maximum: true/false` 都生效。置信度达到
`crop_candidates.qwen_recommended_min_confidence` 的 Qwen 推荐构图中心也会加入每个尺度
的候选，并通过 `composition.qwen_recommended_center_weight` 提供弱评分偏好。该偏好只用于
区分主体/Mask 质量接近的候选，不会取代覆盖、切边与主主体安全区约束。单帧代价采用不对称主次评分：优先保证主主体完整、
不被切边且位于安全区，辅助主体覆盖是较弱软约束，同时保留联合 Mask IoU/覆盖和尺度；
因此 `crop_candidates.fixed_maximum` 为 `true` 时会在固定尺度下搜索位置，为 `false`
时则同时搜索位置和尺度。无 Mask 的 center、OpenCV 和降级帧仍使用旧的外接框评分。
平滑若让 Mask 覆盖率显著恶化，会退回已经过动态规划时序约束的候选框。

每帧围绕主体生成多尺度、多偏移、运动方向留白的目标比例候选框，使用动态规划选择
低代价轨迹，再对中心和尺度做限速平滑。镜头边界两侧分别优化，不跨硬切镜头平滑。
所有框最后统一取整、再次限界，并输出比赛需要的 `[x, y, w]`。

锚点并集 Mask 与 Qwen 多点或 Grounding 多框不一致时，会把各 Qwen 正点追加到最近
对象进行纠偏；窗口缺帧或失败时只回退该窗口，不丢弃整个高光区间的 SAM2 结果。
SAM2 在传播中出现空 Mask 后不会采用第一帧重新出现的结果：后续 Mask 必须连续达到
`tracking.recovery_confirm_frames`（默认 3 帧）才恢复使用；确认期仍使用 Qwen/center
fallback，期间再次缺失会清零连续计数。`diagnostics.jsonl` 的
`recovery_wait_frame_count` 会记录因此进入恢复等待的帧数。
SAM2 模型在整批任务中继续复用；不会在镜头结束时额外销毁 inference state。每个视频
完整处理或失败退出后，若 `tracking.empty_cuda_cache_after_video: true`（默认），流水线会
执行 Python GC 和 `torch.cuda.empty_cache()`，把不再使用的 CUDA reserved block 归还给
驱动。清理前后的 `allocated/reserved/peak` MiB 会写入顶层 `manifest.jsonl` 的
`cuda_memory_cleanup`，用于区分活跃 Tensor 与历史峰值缓存。
`tracking.history_max_frames: 240`（默认）将每个镜头的 SAM2 推理历史限制为含当前帧的
最近 240 帧；30 FPS 下约为 8 秒。每帧清理超龄条件锚点、普通输出、临时输出、点/Mask
提示及已跟踪帧索引，保持原始帧号、对象 ID 和完整的最终裁剪结果。若某对象的条件锚点
全部过期，则将窗口内最新的已有预测作为接续种子；完全没有窗口内历史的对象仅在传播
窗口之间通过官方接口移除。不会把旧锚点改号或每 240 帧重建整个场景，也不改变
`num_maskmem`。设为 `0` 可恢复不限制历史。`_SUCCESS.json.history_stats` 记录清理项数、
接续/移除对象次数以及保留帧数/跨度峰值。该设置会改变长镜头可读取的历史，裁剪结果
不保证与无限历史完全一致；输入压缩帧和已输出结果不属于 SAM2 历史清理范围。
`crop_candidates.fixed_maximum: true` 时，输出始终采用目标比例下的最大合法裁剪框，
只让跟踪结果决定框中心。纯 `center` 后端及区间级 `center` 降级不再生成主体框、偏移、
Mask 或多尺度候选：每帧只保留以 Qwen 推荐构图中心合法化后的唯一最大框；即使
`fixed_maximum: false` 也保持该语义。采样点之间按镜头内线性插值，镜头内没有有效推荐
时使用画面中心；这条唯一候选轨迹跳过单向 EMA，避免最终中心偏离 Qwen 推荐。SAM2 和
光流路径仍执行多候选 DP 与平滑。

将 `visualization.enabled` 设置为 `true` 后，SAM2 仍逐帧传播，但只按
`visualization.sample_fps` 保存两遍生成的决策诊断图。第一遍在右栏列出 Qwen 检测关联点
`Q` 的坐标，但不再把 `subject_point` 画到主画面；主画面绘制主主体构图焦点 `F`、
Grounding DINO 原始框 `D`、绑定稳定 object_id 后的采用框 `G{id}`、逐对象彩色 Mask 与
Mask 质心 `M{id}`。`D/G` 仅在框左上角显示短标签，不绘制检测框中心点。第二遍在构图
规划完成后补画局部候选中心 `C1..Cn`、动态规划选择中心 `DP`、最终平滑裁剪框和绿色输出
中心，并以紫色 `R` 标记 Qwen 的 `recommended_crop_center`；若 `R` 与 DP/输出中心重合，
改用紫色外环避免遮盖内层决策点。右侧信息栏同步显示 `R` 的像素坐标和
`recommended_crop_confidence`。Grounding 短语、分数、对象身份和坐标集中放在右侧信息栏，
候选排名、最终 local cost、Mask IoU、主主体平均/最低覆盖率、辅助主体覆盖率与切边风险
集中放在底部决策栏。默认只在主画面绘制前三个候选中心，并隐藏冗余的联合框。
相同数据还会写入 `tracks.jsonl` 的 `mask_centers` 和 `composition_decision`，便于脱离图片
做统计分析。锚点帧和窗口回退帧可配置为强制保存；结果位于单视频目录下的
`visualizations/<interval_id>/scene_*/`。`save_images` 和 `write_video` 分别控制 JPG
与每镜头 `propagation.mp4`，两者均关闭时不会创建可视化目录。

字体和标记尺寸全部可在 `configs/stage4/sam2_crop.yaml` 的 `visualization` 中调整：
`tag/sidebar/decision_font_*` 控制三类文字，`candidate/dp/final/mask/qwen/focus/fallback_marker_*`
及 `qwen_recommended_marker_*`
控制各类中心点，`raw/selected_detection_box_thickness` 和
`final_crop_box_thickness` 控制主要框线宽。旧配置不含这些字段时使用当前默认值。
候选点绘制为黑色实心圆，圆内只显示排名数字，例如 `1/2/3` 分别对应底部决策栏
中的 `C1/C2/C3`。其他点保留原有语义填充色并统一使用白色描边，`F1`、`M1`、`DP`
等短标识写在圆内；唯一的最终输出点圆内和圆外均不写文字，只通过绿色圆点与绿色裁剪框
表示。若 `DP` 与最终输出中心重合，绿色点外会显示橙色同心环及一个 `DP` 短标签；右栏的
`COMPOSITION CENTERS` 固定列出二者像素坐标和是否重合，底部决策栏也同步列出 DP 坐标。

正常运行：

```powershell
python scripts/run_stage4.py `
  --stage1-dir runs/full/stage1 `
  --stage3-5-dir runs/full/stage3_5 `
  --output-dir runs/full/stage4 `
  --strict
```

可选后端：

- `--backend opencv`：不需要新权重的光流基线。
- `--backend center`：不解码视频，按同镜头 Qwen 点线性插值；仅在镜头无有效点时
  使用固定中心框，也作为其他后端的区间失败降级。
- `--backend sam2 --sam2-checkpoint <权重路径> --sam2-config <模型配置>`：使用官方
  SAM2 视频预测器传播主体 Mask。默认同时启用 Grounding DINO；可用
  `--grounding-model <本地模型目录>` 覆盖模型，或用 `--no-grounding` 仅运行多 Qwen
  点 + SAM2。只有选择该后端时才加载 SAM2、Grounding DINO 和 PyTorch。

每个视频持久化输出：

```text
crops.jsonl         # Stage 5 直接消费的逐帧 [x,y,w]
tracks.jsonl        # 主体 xyxy、置信度和跟踪来源，便于调试
diagnostics.jsonl   # 区间状态、镜头子段数和降级信息
grounding_anchors.jsonl # 每个锚点的原始候选、评分、obj_id、选择与回退信息
_SUCCESS.json
```

## Stage 5：最终提交 JSONL

Stage 5 只把 Stage 4 的 `crops.jsonl` 作为预测来源。它读取原始 `test_index.json`
以严格保持视频行顺序，并从 Stage 1 元数据复核目标比例、总帧数和画面尺寸；不读取
Stage 2 或 Stage 3。导出时删除 Stage 4 的调试字段，仅保留比赛规定字段。

```powershell
python scripts/run_stage5.py `
  --stage1-dir runs/full/stage1 `
  --stage4-dir runs/full/stage4 `
  --output-dir runs/full/stage5 `
  --overwrite
```

`--input-index` 默认取 `configs/paths.yaml` 中的 `input_index`。最终目录包含：

测试单个视频时可指定 `--video-id`。例如下面只读取并生成视频 20 的一行提交
记录，不要求索引中的其他视频已经产生 Stage 4 结果，也不要求 Stage 1/4 批次级
`_SUCCESS.json` 已经生成；指定视频自身仍须具有成功标记：

```powershell
python scripts/run_stage5.py `
  --stage1-dir runs/full/stage1 `
  --stage4-dir runs/full/stage4 `
  --output-dir runs/test_video_20/stage5 `
  --video-id 20 `
  --overwrite
```

```text
submission.jsonl       # 可直接提交的最终文件
validation_report.json # 视频数、预测帧数、空结果数、文件 SHA-256
resolved_config.json
run_manifest.json
_SUCCESS.json
```

也可脱离生成流程单独复核一个提交文件：

```powershell
python scripts/validate_submission.py `
  --submission runs/full/stage5/submission.jsonl `
  --input-index F:/datasets/video-clip/test_index.json `
  --stage1-dir runs/full/stage1
```

## 测试

```powershell
python -m unittest discover -s tests/stage1 -v
python -m unittest discover -s tests/stage2 -v
python -m unittest discover -s tests/stage3 -v
python -m unittest discover -s tests/stage3_5 -v
python -m unittest discover -s tests/stage4 -v
python -m unittest discover -s tests/stage5 -v
```
