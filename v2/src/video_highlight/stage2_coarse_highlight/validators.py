"""Stage 2 输入、候选区间和持久化文件校验。"""

from __future__ import annotations

from pathlib import Path
import math
from typing import Any

from video_highlight.common.atomic_io import read_jsonl
from video_highlight.common.exceptions import ArtifactValidationError


def validate_config(config: dict[str, Any]) -> None:
    for key in ("api", "generation", "video_input", "context", "scoring", "merging", "runtime"):
        if not isinstance(config.get(key), dict):
            raise ArtifactValidationError(f"Stage 2 配置缺少对象字段: {key}")
    if config["runtime"].get("backend", "openai") == "openai":
        for key in ("base_url", "api_key", "model"):
            if not str(config["api"].get(key, "")).strip():
                raise ArtifactValidationError(f"api.{key} 不能为空")
    video_workers = config["runtime"].get("video_workers", 2)
    if isinstance(video_workers, bool) or not isinstance(video_workers, int):
        raise ArtifactValidationError("runtime.video_workers 必须是正整数")
    if video_workers < 1:
        raise ArtifactValidationError("runtime.video_workers 必须大于等于 1")
    selection = config.get("event_selection", {})
    if not isinstance(selection, dict) or selection.get("mode", "disabled") not in ("disabled", "local", "global_text"):
        raise ArtifactValidationError("event_selection.mode 必须为 disabled、local 或 global_text")
    coordinates = selection.get("coordinate_system", "sample_index")
    if coordinates not in ("sample_index", "offset_seconds"):
        raise ArtifactValidationError("event_selection.coordinate_system 必须为 sample_index 或 offset_seconds")
    if coordinates == "offset_seconds" and (selection.get("mode", "disabled") == "disabled"
            or config["video_input"].get("mode", "jpeg_sequence") != "jpeg_sequence"):
        raise ArtifactValidationError("offset_seconds 仅支持启用事件表且使用携带窗口内 PTS 的 jpeg_sequence")
    boundary = config.get("boundary_refinement", {})
    if not isinstance(boundary, dict) or not isinstance(boundary.get("enabled", True), bool):
        raise ArtifactValidationError("boundary_refinement 必须是对象，enabled 必须是布尔值")
    if not isinstance(boundary.get("save_frames", False), bool):
        raise ArtifactValidationError("boundary_refinement.save_frames 必须是布尔值")
    if not isinstance(boundary.get("enable_thinking", False), bool):
        raise ArtifactValidationError("boundary_refinement.enable_thinking 必须是布尔值")
    for name, default in (("radius_sec", 1.0), ("fps", 8.0)):
        value = boundary.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ArtifactValidationError(f"boundary_refinement.{name} 必须为有限正数")
    for name, default, maximum in (("max_side", 768, 4096), ("jpeg_quality", 90, 100)):
        value = boundary.get(name, default)
        if type(value) is not int or not 1 <= value <= maximum:
            raise ArtifactValidationError(f"boundary_refinement.{name} 必须是 1..{maximum} 的整数")
    if 2 * boundary.get("radius_sec", 1.0) * boundary.get("fps", 8.0) + 3 > config["context"].get("max_frames", 64):
        raise ArtifactValidationError("边界窗口帧数超过 context.max_frames，请降低半径或采样率")


def validate_candidates(candidates: list[dict[str, Any]], duration_sec: float) -> None:
    previous_end = -1.0
    ids: set[str] = set()
    for candidate in candidates:
        if "subject_point" in candidate:
            raise ArtifactValidationError("Stage 2 candidate 禁止包含 subject_point")
        candidate_id = str(candidate["candidate_id"])
        if candidate_id in ids:
            raise ArtifactValidationError(f"重复 candidate_id: {candidate_id}")
        ids.add(candidate_id)
        start = float(candidate["start_sec"])
        end = float(candidate["end_sec"])
        if not (0.0 <= start < end <= duration_sec + 1e-6):
            raise ArtifactValidationError(f"候选时间范围非法: {candidate_id} [{start},{end})")
        if start < previous_end - 1e-6:
            raise ArtifactValidationError("合并后的候选仍存在重叠或未按时间排序")
        previous_end = end
        score = float(candidate["coarse_score"])
        if not 0.0 <= score <= 1.0:
            raise ArtifactValidationError(f"候选分数非法: {candidate_id}={score}")


def validate_stage2_artifacts(video_dir: str | Path) -> dict[str, int]:
    root = Path(video_dir)
    required = ["requests.jsonl", "raw_responses.jsonl", "analyses_segment_results.jsonl", "candidates.jsonl", "subject_hints.jsonl"]
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise ArtifactValidationError(f"Stage 2 缺少产物: {', '.join(missing)}")

    # 对实际落盘的结构化产物再做一次字段级检查，避免恢复运行或自定义代码把旧版
    # subject_point 混入新 Stage 2 契约。原始响应仅用于审计，不视为结构化输出。
    candidates = read_jsonl(root / "candidates.jsonl")
    hints = read_jsonl(root / "subject_hints.jsonl")
    analyses = read_jsonl(root / "analyses_segment_results.jsonl")
    if any("subject_point" in row for row in candidates):
        raise ArtifactValidationError("Stage 2 candidates.jsonl 禁止包含 subject_point")
    if any("subject_point" in row for row in hints):
        raise ArtifactValidationError("Stage 2 subject_hints.jsonl 禁止包含 subject_point")
    if any(
        "subject_point" in candidate
        for analysis in analyses
        for candidate in analysis.get("candidates", [])
        if isinstance(candidate, dict)
    ):
        raise ArtifactValidationError("Stage 2 analyses_segment_results.jsonl 禁止包含 subject_point")
    return {"artifact_files": len(required)}
