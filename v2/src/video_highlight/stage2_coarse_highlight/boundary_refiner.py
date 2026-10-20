"""逐张判断候选边界采样图；帧选择与 PTS 换算分离。"""

from __future__ import annotations

import json
import base64
import math
from bisect import bisect_right
from pathlib import Path
from typing import Any

from video_highlight.common.atomic_io import read_jsonl, write_jsonl
from video_highlight.common.exceptions import ArtifactValidationError, ExternalToolError
from video_highlight.common.frame_timeline import FrameTimeline, timeline_from_metadata
from video_highlight.common.hashing import mapping_sha256

from .qwen_adapter import ModelResponseError, QwenBackend
from .boundary_guard import apply_boundary_guard
from .response_parser import ResponseParseError, _balanced_json_object

BOUNDARY_VERSION = "single_frame_denoise.v8"


def sample_boundary(timeline: FrameTimeline, center: float, radius: float, fps: float,
                    side: str = "start") -> list[int]:
    """在边界时间的 center±radius 采样：起点用帧首 PTS，终点用帧尾 PTS。"""
    if side not in ("start", "end"):
        raise ValueError(f"未知边界类型: {side}")
    low, high = max(0.0, center - radius), min(timeline.duration_sec, center + radius)
    frames = set()
    exclusive = int(side == "end")

    def add(frame: int) -> None:
        if 0 <= frame < timeline.frame_count:
            boundary_time = timeline.frame_time(frame + exclusive)
            if low - 1e-9 <= boundary_time <= high + 1e-9:
                frames.add(frame)

    for index in range(math.floor((high - low) * fps + 1e-9) + 1):
        add(timeline.ceil_frame(low + index / fps) - exclusive)
    # 搜索上限取最后一个合法边界，再转回其对应的可见帧；EOF 同样适用。
    last_boundary = bisect_right(timeline.boundaries_sec, high + 1e-9) - 1
    last_frame = last_boundary - 1 if exclusive else min(last_boundary, timeline.frame_count - 1)
    for frame in (timeline.ceil_frame(low) - exclusive, last_frame,
                  timeline.ceil_frame(center) - exclusive):
        add(frame)
    return sorted(frames)


def decode_frames(metadata: dict[str, Any], frames: list[int], max_side: int, quality: int) -> dict[int, bytes]:
    """从头顺序计数解码，避免 VFR seek 将帧号映射到错误画面；不写图片。"""
    import cv2

    if not frames:
        return {}
    source = str(metadata["source_path"])
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise ArtifactValidationError(f"无法打开边界采样源视频: {source}")
    selected = set(frames)
    result = {}
    try:
        for index in range(max(frames) + 1):
            if not capture.grab():
                raise ArtifactValidationError(f"源视频在帧 {index} 提前结束")
            if index not in selected:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                raise ArtifactValidationError(f"无法解码源视频帧 {index}")
            height, width = frame.shape[:2]
            scale = min(1.0, max_side / max(height, width))
            if scale < 1:
                frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                                   interpolation=cv2.INTER_AREA)
            ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                raise ArtifactValidationError(f"边界帧 {index} JPEG 编码失败")
            result[index] = data.tobytes()
    finally:
        capture.release()
    return result


def frame_decision_schema() -> dict[str, Any]:
    return {"type": "json_schema", "json_schema": {
        "name": "boundary_single_frame", "schema": {
            "type": "object", "properties": {"keep": {"type": ["boolean", "null"]}},
            "required": ["keep"], "additionalProperties": False}}}


def parse_frame_decision(text: str) -> bool | None:
    try:
        payload = json.loads(_balanced_json_object(text))
    except json.JSONDecodeError as error:
        raise ResponseParseError(f"单帧边界 JSON 无效: {error}") from error
    if not isinstance(payload, dict) or "keep" not in payload or (payload["keep"] is not None and type(payload["keep"]) is not bool):
        raise ResponseParseError("单帧边界响应 keep 必须是布尔值或 null")
    return payload["keep"]


def parse_selection(text: str, frames: list[int], side: str) -> int | None:
    """保留帧必须是一个连续采样段；空、未知或多段不能可靠细化边界。"""
    try:
        payload = json.loads(_balanced_json_object(text))
    except json.JSONDecodeError as error:
        raise ResponseParseError(f"边界 JSON 无效: {error}") from error
    if not isinstance(payload, dict) or "keep_indices" not in payload:
        raise ResponseParseError("边界响应缺少 keep_indices")
    keep = payload["keep_indices"]
    if keep is None or keep == []:
        return None
    if (not isinstance(keep, list) or any(type(value) is not int or not 0 <= value < len(frames) for value in keep)
            or len(set(keep)) != len(keep)):
        raise ResponseParseError("keep_indices 必须是本次输入图局部序号的无重复数组或 null")
    positions = sorted(keep)
    if positions != list(range(positions[0], positions[-1] + 1)):
        raise ResponseParseError("保留帧不连续，不能确定单个边界")
    return frames[positions[0] if side == "start" else positions[-1]]


def _keep_runs(mask: list[bool | None]) -> list[list[int]]:
    runs: list[list[int]] = []
    for index, kept in enumerate(mask):
        if kept is True:
            if runs and runs[-1][-1] == index - 1:
                runs[-1].append(index)
            else:
                runs.append([index])
    return runs


def denoise_decisions(decisions: list[bool | None], frames: list[int], timeline: FrameTimeline,
                      center: float, side: str) -> dict[str, Any]:
    """先删除孤立保留点，再一次性填单帧空洞，最后按长度及 PTS 距离选段。"""
    mask = list(decisions)
    result: dict[str, Any] = {"status": "skipped_unknown", "filtered_kept": mask,
                              "removed_isolated_indices": [], "filled_gap_indices": [],
                              "runs": [], "selected_indices": None}
    # null/失败不参与修正；整端继续按原规则回退，不能擅自补成保留或舍弃。
    if any(value is None for value in mask):
        return result
    original_runs = _keep_runs(mask)
    removed = [run[0] for run in original_runs if len(run) == 1] if any(len(run) >= 2 for run in original_runs) else []
    for index in removed:
        mask[index] = False
    # 从同一份去孤立点结果判断所有空洞，避免原地连锁修改。
    filled = [i for i in range(1, len(mask) - 1) if not mask[i] and mask[i - 1] and mask[i + 1]]
    for index in filled:
        mask[index] = True
    runs = _keep_runs(mask)
    def priority(run: list[int]) -> tuple[int, float, int]:
        frame = frames[run[0]] if side == "start" else frames[run[-1]] + 1
        return (-len(run), abs(timeline.frame_time(frame) - center), run[0])
    selected = min(runs, key=priority) if runs else []
    result.update(status="applied", removed_isolated_indices=removed, filled_gap_indices=filled,
                  runs=runs, selected_indices=selected)
    return result


def refine_candidates(candidates: list[dict[str, Any]], metadata: dict[str, Any], backend: QwenBackend,
                      config: dict[str, Any], work_dir: Path) -> list[dict[str, Any]]:
    options = config.get("boundary_refinement", {})
    if not options.get("enabled", True) or not candidates:
        return candidates
    timeline = timeline_from_metadata(metadata)
    radius, fps = float(options.get("radius_sec", 1.0)), float(options.get("fps", 8.0))
    max_side, quality = int(options.get("max_side", 768)), int(options.get("jpeg_quality", 90))
    save_frames = bool(options.get("save_frames", False))
    enable_thinking = bool(options.get("enable_thinking", False))
    log_path = work_dir / "boundary_refinements.jsonl"
    records = read_jsonl(log_path) if log_path.is_file() else []
    completed = {record["key"]: record for record in records}
    plans = []
    needed: set[int] = set()
    for candidate in candidates:
        key = mapping_sha256({"version": BOUNDARY_VERSION, "candidate": candidate,
                              "options": options, "source": str(metadata["source_path"])})
        windows = {side: sample_boundary(timeline, float(candidate[f"{side}_sec"]), radius, fps, side=side)
                   for side in ("start", "end")}
        plans.append((candidate, key, windows))
        if key not in completed:
            needed.update(frame for frames in windows.values() for frame in frames)
    images = decode_frames(metadata, sorted(needed), max_side, quality)
    results = []
    for candidate, key, windows in plans:
        if key in completed:
            updated, guarded_record = apply_boundary_guard(candidate, completed[key], config)
            if guarded_record != completed[key]:
                records = [guarded_record if row["key"] == key else row for row in records]
                completed[key] = guarded_record
                write_jsonl(log_path, records)
            results.append(updated)
            continue
        record: dict[str, Any] = {"key": key, "candidate_id": candidate["candidate_id"],
                                 "subject": candidate.get("subject"), "reason": candidate.get("reason"),
                                 "source_path": str(metadata["source_path"]), "fps": fps,
                                 "radius_sec": radius, "max_side": max_side, "jpeg_quality": quality,
                                 "coarse_times": {k: candidate[k] for k in ("start_sec", "end_sec")},
                                 "enable_thinking": enable_thinking, "boundaries": {}}
        updated = dict(candidate)
        for side, frames in windows.items():
            detail: dict[str, Any] = {"samples": [{"index": i, "frame_id": f,
                                                  "pts_sec": timeline.frame_time(f), "kept": None}
                                                 for i, f in enumerate(frames)]}
            record["boundaries"][side] = detail
            if not frames:
                detail["status"] = "fallback_no_samples"
                continue
            if save_frames:
                # 保存未经标注和二次编码的实际输入 JPEG；在 HTTP 前写入，失败也能排查。
                image_dir = work_dir / "boundary_frames" / str(candidate["candidate_id"]) / side
                image_dir.mkdir(parents=True, exist_ok=True)
                for sample in detail["samples"]:
                    image_path = image_dir / f"index_{sample['index']:03d}_frame_{sample['frame_id']:08d}.jpg"
                    image_path.write_bytes(images[sample["frame_id"]])
                    sample["image_path"] = image_path.relative_to(work_dir).as_posix()
            side_text = "起点" if side == "start" else "终点"
            system = ("你只判断随附的一张图片是否属于已有高光应保留的过程或结果。"
                      "依据 subject 和 reason 判断，不重新选择高光、主体或评分。"
                      "只输出一个JSON对象：keep=true表示保留，false表示舍弃，null表示无法确定。"
                      "不输出序号、时间、解释或其他字段。")
            context = (f"subject={candidate.get('subject')}\nreason={candidate.get('reason', '')}\n"
                       f"本次细化{side_text}，只判断当前这一帧是否应保留。")
            detail["request_mode"] = "single_frame"
            detail["selected_index"] = None
            detail["selected_frame"] = None
            if config.get("runtime", {}).get("persist_request_descriptors", True):
                detail["request"] = {"system_prompt": system, "user_prompt": context,
                                     "image_count_per_request": 1, "enable_thinking": enable_thinking}
            for sample in detail["samples"]:
                prompt = context + f"\n当前局部序号 index={sample['index']}，无需返回序号。"
                image_item = {"type": "image_url", "image_url": {
                    "url": "data:image/jpeg;base64," + base64.b64encode(images[sample["frame_id"]]).decode("ascii")}}
                try:
                    response = backend.analyze(system, prompt, image_item,
                                               response_format=frame_decision_schema(),
                                               enable_thinking=enable_thinking)
                    if config.get("runtime", {}).get("persist_raw_responses", True):
                        sample["response"] = response.to_dict()
                    sample["kept"] = parse_frame_decision(response.text)
                    sample["status"] = "classified"
                except (ResponseParseError, ExternalToolError) as error:
                    if isinstance(error, ModelResponseError):
                        sample["response"] = error.response.to_dict()
                    sample.update(status="fallback_error", error=str(error))
            has_errors = any(sample["status"] == "fallback_error" for sample in detail["samples"])
            raw_decisions = [sample["kept"] for sample in detail["samples"]]
            denoised = denoise_decisions(raw_decisions, frames, timeline, float(candidate[f"{side}_sec"]), side)
            keep_indices = denoised["selected_indices"]
            detail["raw_keep_indices"] = [i for i, kept in enumerate(raw_decisions) if kept is True]
            detail["filtered_keep_indices"] = [i for i, kept in enumerate(denoised["filtered_kept"]) if kept is True]
            detail["denoise"] = {k: v for k, v in denoised.items() if k != "filtered_kept"}
            for sample, filtered in zip(detail["samples"], denoised["filtered_kept"]):
                sample["raw_kept"] = sample["kept"]
                sample["filtered_kept"] = filtered
                sample["selected"] = sample["index"] in keep_indices if keep_indices is not None else None
            detail["keep_indices"] = keep_indices
            try:
                selected = parse_selection(json.dumps({"keep_indices": keep_indices}), frames, side)
                detail["selected_index"] = frames.index(selected) if selected is not None else None
                detail["selected_frame"] = selected
                detail["status"] = "fallback_error" if has_errors else "refined" if selected is not None else "fallback_uncertain"
                if selected is not None:
                    mapped = timeline.frame_time(selected if side == "start" else selected + 1)
                    # 结束边界用下一帧 PTS，仍严格限制最终秒值的移动范围。
                    if abs(mapped - float(candidate[f"{side}_sec"])) <= radius + 1e-9:
                        updated[f"{side}_sec"] = mapped
                    else:
                        detail["status"] = "fallback_outside_radius"
            except (ResponseParseError, ExternalToolError) as error:
                detail.update(status="fallback_error", error=str(error))
        if updated["end_sec"] <= updated["start_sec"]:
            updated = dict(candidate)
            record["status"] = "fallback_crossed_boundaries"
        else:
            record["status"] = "completed"
        record["result_times"] = {k: updated[k] for k in ("start_sec", "end_sec")}
        updated, record = apply_boundary_guard(candidate, record, config)
        records.append(record)
        write_jsonl(log_path, records)
        results.append(updated)
    return results
