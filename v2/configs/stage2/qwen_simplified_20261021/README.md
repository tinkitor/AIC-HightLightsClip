# Qwen Stage2 2026-10-21 冻结配置

本目录保存 426 视频简化提示词实验及 12 个空结果复核实验的配置。配置和四个策略模块从实际运行目录复制；SHA256 见 provenance.json。首次结果保留在实验输出目录，不纳入 Git。

- 正常全量：`all_highlights.simplified.v2`（simplified_selection_policy）。
- 空结果复核：`empty_highlight_review.v1`（empty_review_policy），仅用于复核名单。
- 原版对照：`all_highlights.v1`（direct_selection_policy）。
- 思考预算 1024，总上限 4096，温度 0；边界关闭思考并移除预算字段。
- 保留真实 PTS 秒数映射、0.6/0.4 评分、0.44 阈值和 minimum_duration_fallback.v1。窗口可空，整视频为空仍失败；复核不绕过评分，不伪造保底。

## 使用已有模型服务

从 v2 目录运行，先设置 PYTHONPATH=src；下面示例仅连接已启动服务。替换输入/输出目录、地址和模型别名。每轮必须使用独立输出目录，不覆盖首轮。

```python
import json
from pathlib import Path
from video_highlight.stage2_coarse_highlight import pipeline, cli
from video_highlight.stage2_coarse_highlight import empty_review_policy as policy

settings = Path("configs/stage2/qwen_simplified_20261021")
policy.WINDOW_IDS = json.loads((settings / "empty_review_window_ids.json").read_text())
policy.install(pipeline)
args = ["--stage1-dir", "/path/to/1016/stage1",
        "--output-dir", "/path/to/new-review/stage2",
        "--config", str(settings / "config_new.json"),
        "--prompts", str(settings / "prompts_1016.json"),
        "--base-url", "http://127.0.0.1:18040/v1", "--model", "actual-service-alias"]
for video_id in policy.WINDOW_IDS:
    args += ["--video-id", video_id]
raise SystemExit(cli.main(args))
```

全量使用 simplified_selection_policy.install(pipeline)，移除 WINDOW_IDS 和 video-id 限定。普通 CLI 不会自动安装这些策略；不要启用 event_selection，分支原有事件表路径保留供其他实验使用。每个进程仅安装一种策略。复核其他视频时，应从真实 Stage1 窗口清单构造 WINDOW_IDS，不把多窗口视频误标为完整视频。

## 集群运行约束

每作业 2 CPU、1 GPU，申请 16384 MiB，服务预算 16 GiB；每服务一个视频线程。Qwen3.5-4B-AWQ，服务 dtype=bfloat16，tensor_parallel_size=1，max_model_len=32768，max_num_seqs=4，max_num_batched_tokens=4096，reasoning_parser=qwen3。服务沿用编译模式。服务显存比例按物理卡容量换算为 16 GiB。

调度器须按物理 GPU UUID 使用节点锁，从服务启动持有至服务退出，覆盖粗选和边界请求；不同 GPU 可并行。上面的 CLI 示例本身不提供跨进程锁或任务调度，不能替代集群 worker 的互斥与原子认领。禁止本地推理、自动重试失败视频及启动下游。

分支保留已有事件表模块和边界修复；没有用实验快照覆盖整条 pipeline。冻结配置未启用事件表，策略 install 替换直接选择的五个入口。运行时仅服务地址/模型别名按实际私有服务覆盖。
