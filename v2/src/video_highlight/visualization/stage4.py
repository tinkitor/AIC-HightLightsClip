"""Stage 4 离线可视化：正式裁剪框、主体轨迹与构图决策。

只读取 Stage 1 和 Stage 4 成功产物，不加载跟踪模型。输出结构和样式沿用
stage3_5：<output>/<video_id>/<interval_id>/frame_XXXXXXXX.jpg、
可选 composition.mp4，以及逐视频 manifest.json 和批次 summary.json。
坐标以 Stage 1 的显示尺寸为基准；不从主体框重新计算正式裁剪结果。

在 v2 下设置 PYTHONPATH=src 后运行：
python -m video_highlight.visualization stage4
    --stage1-dir F:/datasets/video-clip-fusai/results/stage1
    --stage4-dir F:/datasets/video-clip-fusai/results/stage4
    --output-dir runs/visualization/stage4 --video-id 0 --write-video

默认逐帧输出 JPG；--frame-step 30 每 30 帧绘制一次；--no-images 只保留视频。
省略 --video-id 会遍历全部成功视频。旧产物缺少 PTS 时只读探测原视频，路径迁移
由 --paths-config 的 video_root 处理。可选 --config 沿用 Stage 3.5 的侧栏样式字段，
并支持 draw_subject_box、draw_grounding_boxes、draw_mask_centers、
draw_candidate_centers、draw_recommended_center 和 max_candidate_centers。
"""

from __future__ import annotations

import math
import shutil
import tempfile
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from video_highlight.common.atomic_io import read_jsonl, write_json
from video_highlight.common.exceptions import ArtifactValidationError
from video_highlight.common.frame_timeline import attach_frame_timeline, probe_frame_timeline
from video_highlight.common.timed_video import encode_timed_images
from video_highlight.stage3_5_subject_point.frame_sampler import sample_interval

from .stage3_5 import (
    _append_sidebar, _draw_round_marker, _read_object, _safe_component,
    _source_path, _target_color, _write_jpeg,
)

_CROP_COLOR = (180, 0, 180)
_SUBJECT_COLOR = (80, 220, 120)
_QWEN_COLOR = (0, 215, 255)
_TEXT_COLOR = (225, 225, 225)
_DEFAULT_CONFIG = {
    "sidebar_width": 460, "sidebar_font_size": 18, "sidebar_line_height": 25,
    "font_path": "", "marker_radius": 10, "marker_border_thickness": 2,
    "box_thickness": 2, "draw_subject_box": True, "draw_recommended_center": True,
    "draw_mask_centers": True, "draw_candidate_centers": True,
    "max_candidate_centers": 5,
    "draw_grounding_boxes": True,
}


def _numbers(value: Any, count: int, name: str) -> tuple[float, ...]:
    if (not isinstance(value, (list, tuple)) or len(value) != count
            or any(isinstance(x, bool) or not isinstance(x, (int, float))
                   or not math.isfinite(x) for x in value)):
        raise ArtifactValidationError(f"{name} 必须包含 {count} 个有限数值")
    return tuple(float(x) for x in value)


def _geometry(metadata: dict[str, Any]) -> tuple[float, float, float]:
    width, height = _numbers([
        metadata.get("display_width", metadata.get("width")),
        metadata.get("display_height", metadata.get("height")),
    ], 2, "画面尺寸")
    rw, rh = _numbers(metadata.get("targetRatioWH", [16, 9]), 2, "targetRatioWH")
    if min(width, height, rw, rh) <= 0:
        raise ArtifactValidationError("画面尺寸和 targetRatioWH 必须为正数")
    return width, height, rh / rw


def _crop_box(row: dict[str, Any], metadata: dict[str, Any]) -> tuple[float, ...]:
    width, height, ratio = _geometry(metadata)
    x, y, w = _numbers(row.get("bboxes"), 3, "bboxes")
    h = w * ratio
    if min(x, y) < 0 or w <= 0 or x + w > width + 1e-6 or y + h > height + 1e-6:
        raise ArtifactValidationError(f"Stage 4 裁剪框越界: {row.get('frame')}/{row.get('bboxes')}")
    return x, y, w, h


def render_stage4_frame(
    frame_bgr: np.ndarray,
    crop: dict[str, Any],
    *,
    metadata: dict[str, Any],
    track: dict[str, Any] | None = None,
    diagnostic: dict[str, Any] | None = None,
    grounding_anchor: dict[str, Any] | None = None,
    timestamp_sec: float | None = None,
    visualization_config: dict[str, Any] | None = None,
) -> np.ndarray:
    """在原帧副本上绘制像素坐标，缩放后追加与 Stage 3.5 一致的证据栏。"""
    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ArtifactValidationError("可视化输入帧必须是 HxWx3 BGR 图像")
    config = {**_DEFAULT_CONFIG, **(visualization_config or {})}
    track, diagnostic = track or {}, diagnostic or {}
    canvas = frame_bgr.copy()
    height, width = canvas.shape[:2]
    source_w, source_h, _ = _geometry(metadata)
    sx, sy = width / source_w, height / source_h
    thickness = max(1, int(config["box_thickness"]))

    def pixel(x: float, y: float) -> tuple[int, int]:
        return min(width - 1, max(0, round(x * sx))), min(height - 1, max(0, round(y * sy)))

    def marker(point: Any, label: str, color: tuple[int, int, int]) -> None:
        x, y = _numbers(point, 2, label)
        _draw_round_marker(canvas, pixel(x, y), int(config["marker_radius"]),
                           int(config["marker_border_thickness"]), label, color)

    if grounding_anchor and config["draw_grounding_boxes"]:
        for obj in grounding_anchor.get("selected_objects", []):
            x1, y1, x2, y2 = _numbers(obj["box_xyxy"], 4, "grounding box")
            cv2.rectangle(canvas, pixel(x1, y1), pixel(x2, y2),
                          _target_color(str(obj["object_id"])), thickness)
    subject = track.get("subject_box_xyxy")
    if subject is not None and config["draw_subject_box"]:
        x1, y1, x2, y2 = _numbers(subject, 4, "subject_box_xyxy")
        cv2.rectangle(canvas, pixel(x1, y1), pixel(x2, y2), _SUBJECT_COLOR, thickness)
    decision = track.get("composition_decision") or {}
    if config["draw_candidate_centers"]:
        for candidate in decision.get("top_local_candidates", [])[:max(0, int(config["max_candidate_centers"]))]:
            marker(candidate["center_xy"], str(candidate["rank"]), (190, 190, 190))
    if config["draw_mask_centers"]:
        for object_id, center in (track.get("mask_centers") or {}).items():
            marker(center, f"M{object_id}", _target_color(str(object_id)))
            if str(object_id) in {str(v) for v in track.get("primary_object_ids", [])}:
                cx, cy = _numbers(center, 2, "mask center")
                cv2.circle(canvas, pixel(cx, cy), int(config["marker_radius"]) + 4,
                           _QWEN_COLOR, thickness, cv2.LINE_AA)
    recommended = track.get("recommended_crop_center_xy")
    if recommended is not None and config["draw_recommended_center"]:
        marker(recommended, "Q", _QWEN_COLOR)
    x, y, w, h = _crop_box(crop, metadata)
    cv2.rectangle(canvas, pixel(x, y), pixel(x + w, y + h), _CROP_COLOR, thickness)
    # 十字保留与 Q/M 重合的圆标记，便于比较最终中心。
    cv2.drawMarker(canvas, pixel(x + w / 2, y + h / 2), _CROP_COLOR,
                   cv2.MARKER_CROSS, 26, thickness, cv2.LINE_AA)
    source = str(track.get("source", crop.get("track_source", "unknown")))
    confidence = float(track.get("confidence", crop.get("track_confidence", 0.0)))

    def number(value: Any) -> str:
        return "n/a" if value is None else f"{float(value):.3f}"

    lines = [
        ("STAGE 4 SUBJECT & COMPOSITION", (255, 255, 255)),
        (f"frame={crop['frame']}" + (f"  time={timestamp_sec:.3f}s" if timestamp_sec is not None else ""), _TEXT_COLOR),
        (f"interval={crop.get('interval_id', '')}", _TEXT_COLOR),
        (f"最终裁剪 [x,y,w,h]=[{x:.1f},{y:.1f},{w:.1f},{h:.1f}]", _CROP_COLOR),
        (f"主体框={subject}", _SUBJECT_COLOR),
        (f"Q 推荐中心={recommended}", _QWEN_COLOR),
        (f"track={source}  confidence={confidence:.3f}", _TEXT_COLOR),
        (f"objects={track.get('object_count', crop.get('track_object_count', 0))}  primary={track.get('primary_object_ids', [])}", _TEXT_COLOR),
        (f"区间状态={diagnostic.get('status', 'unknown')}", _TEXT_COLOR),
        (f"composition={track.get('composition_mode', 'unknown')}", _TEXT_COLOR),
        (f"candidates={decision.get('candidate_count', 0)}  final_cost={number(decision.get('final_local_cost'))}", _TEXT_COLOR),
    ]
    metrics = track.get("mask_crop_metrics") or {}
    if metrics:
        lines.append((f"coverage={number(metrics.get('coverage'))}  primary={number(metrics.get('primary_coverage'))}  IoU={number(metrics.get('iou'))}", _TEXT_COLOR))
    if diagnostic.get("message"):
        lines.append((str(diagnostic["message"]), (80, 140, 255)))
    if grounding_anchor:
        for obj in grounding_anchor.get("selected_objects", []):
            lines.append((f"M{obj['object_id']}: {obj.get('phrase', '')}  score={float(obj.get('score', 0)):.3f}", _target_color(str(obj["object_id"]))))
    lines.append(("紫框/十字: 最终裁剪  绿框: 主体  Q: 推荐中心  M: mask 中心 (黄环为主目标)  数字: 候选排名", _TEXT_COLOR))
    return _append_sidebar(canvas, lines, config)


def _load_artifacts(root: Path, video_id: str, metadata: dict[str, Any]) -> tuple[list, dict, dict]:
    paths = [root / name for name in ("crops.jsonl", "tracks.jsonl", "diagnostics.jsonl")]
    for path in paths:
        if not path.is_file():
            raise ArtifactValidationError(f"缺少 Stage 4 产物: {path}")
    crops, tracks, diagnostics = [read_jsonl(path) for path in paths]
    for row in crops + tracks + diagnostics:
        if (row.get("schema_version") != "stage4.v1" or str(row.get("video_id")) != video_id
                or not isinstance(row.get("interval_id"), str) or not row["interval_id"]):
            raise ArtifactValidationError("Stage 4 schema_version、video_id 或 interval_id 不匹配")
    previous = -1
    crop_keys = set()
    for row in crops:
        frame = row.get("frame")
        if type(frame) is not int or not previous < frame < int(metadata["frame_count"]):
            raise ArtifactValidationError(f"Stage 4 帧越界、重复或未排序: {frame}")
        previous = frame
        _crop_box(row, metadata)
        crop_keys.add((row["interval_id"], frame))
    track_map = {}
    for row in tracks:
        if type(row.get("frame")) is not int:
            raise ArtifactValidationError("Stage 4 track.frame 必须为整数")
        key = row["interval_id"], row["frame"]
        if key in track_map or key not in crop_keys:
            raise ArtifactValidationError(f"Stage 4 track 重复或没有匹配裁剪框: {key}")
        _numbers(row.get("subject_box_xyxy"), 4, "subject_box_xyxy")
        track_map[key] = row
    if set(track_map) != crop_keys:
        raise ArtifactValidationError("Stage 4 crops/tracks 帧不一致")
    diagnostic_map = {}
    for row in diagnostics:
        if row["interval_id"] in diagnostic_map:
            raise ArtifactValidationError("Stage 4 diagnostics 区间重复")
        diagnostic_map[row["interval_id"]] = row
    return crops, track_map, diagnostic_map


def _check_output(output: Path, inputs: Iterable[Path]) -> None:
    for source in inputs:
        if output == source or output in source.parents or source in output.parents:
            raise ArtifactValidationError(f"可视化输出与输入目录重叠: {output}")


def visualize_stage4_video(
    stage1_dir: str | Path, stage4_dir: str | Path, output_dir: str | Path, video_id: str,
    *, paths_config: dict[str, Any] | None = None, save_images: bool = True,
    write_video: bool = False, preview_fps: float | None = None, frame_step: int = 1,
    max_side: int = 1600, jpeg_quality: int = 92, decoder: str = "auto",
    ffmpeg_bin: str = "ffmpeg", ffprobe_bin: str = "ffprobe",
    visualization_config: dict[str, Any] | None = None, overwrite: bool = False,
) -> dict[str, Any]:
    """读取逐帧产物；frame_step 抽帧仍保留真实 PTS 时长。"""
    if not save_images and not write_video:
        raise ArtifactValidationError("save_images 和 write_video 不能同时关闭")
    if type(frame_step) is not int or frame_step < 1 or max_side < 0:
        raise ArtifactValidationError("frame_step 必须为正整数，max_side 不能为负数")
    if preview_fps is not None and (not math.isfinite(preview_fps) or preview_fps <= 0):
        raise ArtifactValidationError("preview_fps 必须为正数")
    video_id = str(video_id)
    if not video_id or video_id in {".", ".."} or any(c in video_id for c in '/\\:'):
        raise ArtifactValidationError("非法 video_id")
    stage1_root, stage4_root = Path(stage1_dir).resolve(), Path(stage4_dir).resolve()
    output_root = Path(output_dir).resolve()
    _check_output(output_root, [stage1_root, stage4_root])
    stage1_video, stage4_video = stage1_root / "videos" / video_id, stage4_root / "videos" / video_id
    for directory in (stage1_video, stage4_video):
        if not (directory / "_SUCCESS.json").is_file():
            raise ArtifactValidationError(f"缺少成功标记: {directory}")
    metadata = _read_object(stage1_video / "metadata.json")
    _geometry(metadata)
    crops, tracks, diagnostics = _load_artifacts(stage4_video, video_id, metadata)
    source = _source_path(metadata, video_id, paths_config or {}) if crops else None
    timeline = None
    timeline_source = "empty"
    if crops:
        if (stage1_video / str(metadata.get("frame_timeline_file", "frame_timeline.npz"))).is_file():
            timeline = attach_frame_timeline(metadata, stage1_video)
            timeline_source = "stage1"
        else:
            # 兼容未持久化 PTS 的历史运行；只读探测，不用平均 FPS 伪造时间轴。
            timeline = probe_frame_timeline(source, float(metadata["duration_sec"]), ffprobe_bin)
            if timeline.frame_count != int(metadata["frame_count"]):
                raise ArtifactValidationError("本地原视频帧数与 Stage 1 metadata 不一致")
            timeline_source = "source_probe"
    anchors = {}
    anchor_path = stage4_video / "grounding_anchors.jsonl"
    if anchor_path.is_file():
        for row in read_jsonl(anchor_path):
            if str(row.get("video_id")) != video_id:
                raise ArtifactValidationError("grounding_anchors video_id 不一致")
            key = row.get("interval_id"), row.get("frame")
            if key in anchors:
                raise ArtifactValidationError(f"grounding_anchors 帧重复: {key}")
            anchors[key] = row
    output = output_root / _safe_component(video_id)
    if output.exists() and not overwrite:
        raise ArtifactValidationError(f"可视化输出已存在，请使用 --overwrite: {output}")
    if output.is_symlink():
        raise ArtifactValidationError(f"输出目录不能为符号链接: {output}")
    grouped = defaultdict(list)
    for crop in crops:
        grouped[crop["interval_id"]].append(crop)
    names = [_safe_component(interval_id) for interval_id in grouped]
    if len({name.casefold() for name in names}) != len(names):
        raise ArtifactValidationError("区间 ID 转为目录名后发生冲突")
    # 所有工作先进入临时目录；解码/编码失败时保留已有的成功输出。
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".stage4-viz-", dir=output_root) as temporary:
        work = Path(temporary) / "result"
        work.mkdir()
        results, image_count = [], 0
        for interval_id, rows in grouped.items():
            frames = [row["frame"] for row in rows]
            if any(b != a + 1 for a, b in zip(frames, frames[1:])):
                raise ArtifactValidationError(f"Stage 4 区间逐帧产物不连续: {interval_id}")
            selected = rows[::frame_step]
            interval_dir = work / _safe_component(interval_id)
            interval_dir.mkdir()
            with tempfile.TemporaryDirectory(prefix="stage4-frames-") as image_temp:
                image_paths = []
                # 限制 JPEG 采样缓存，长区间不一次性解码到内存。
                for offset in range(0, len(selected), 64):
                    batch = selected[offset:offset + 64]
                    samples = sample_interval(
                        source, [row["frame"] for row in batch], float(metadata["fps"]),
                        jpeg_quality=max(90, jpeg_quality), max_side=max_side,
                        decoder=decoder, ffmpeg_bin=ffmpeg_bin, timeline=timeline,
                    )
                    for crop, sample in zip(batch, samples, strict=True):
                        if sample.frame != crop["frame"]:
                            raise ArtifactValidationError("解码帧与 Stage 4 帧号不一致")
                        frame = cv2.imdecode(np.frombuffer(sample.jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                        rendered = render_stage4_frame(
                            frame, crop, metadata=metadata, track=tracks[(interval_id, crop["frame"])],
                            diagnostic=diagnostics.get(interval_id), timestamp_sec=timeline.frame_time(crop["frame"]),
                            grounding_anchor=anchors.get((interval_id, crop["frame"])),
                            visualization_config=visualization_config,
                        )
                        image_path = (interval_dir if save_images else Path(image_temp)) / f"frame_{sample.frame:08d}.jpg"
                        _write_jpeg(image_path, rendered, jpeg_quality)
                        image_count += int(save_images)
                        image_paths.append(image_path)
                if write_video:
                    times = [timeline.frame_time(row["frame"]) for row in selected]
                    end = timeline.frame_time(frames[-1] + 1)
                    durations = ([1.0 / preview_fps] * len(times) if preview_fps is not None else
                                 [b - a for a, b in zip(times, times[1:] + [end])])
                    encode_timed_images(image_paths, durations, interval_dir / "composition.mp4",
                                        {"ffmpeg_bin": ffmpeg_bin, "ffprobe_bin": ffprobe_bin})
            centers = [(row["bboxes"][0] + row["bboxes"][2] / 2,
                        row["bboxes"][1] + row["bboxes"][2] * _geometry(metadata)[2] / 2) for row in rows]
            jumps = [math.dist(a, b) for a, b in zip(centers, centers[1:])]
            results.append({
                "interval_id": interval_id, "directory": interval_dir.name,
                "frame_count": len(rows), "sample_count": len(selected),
                "first_frame": frames[0], "end_frame": frames[-1] + 1,
                "preview_video": "composition.mp4" if write_video else None,
                "diagnostic": diagnostics.get(interval_id),
                "track_source_counts": dict(Counter(str(row.get("track_source", "unknown")) for row in rows)),
                "crop_center_mean_jump_px": sum(jumps) / len(jumps) if jumps else 0.0,
                "crop_center_max_jump_px": max(jumps, default=0.0),
            })
        manifest = {
            "visualization": "stage4_subject_crop", "schema_version": "stage4.v1",
            "video_id": video_id, "source_video": str(source) if source else None,
            "source_fps": metadata["fps"], "timebase_version": "pts.v1",
            "timeline_source": timeline_source,
            "frame_count": len(crops), "sample_count": sum(r["sample_count"] for r in results),
            "image_count": image_count, "interval_count": len(results), "intervals": results,
            "frame_step": frame_step, "preview_fps": preview_fps,
            "save_images": save_images, "write_video": write_video,
            "decoder": decoder, "max_side": max_side,
        }
        write_json(work / "manifest.json", manifest)
        if output.exists():
            # 已验证目标为输出根目录的直接子目录，且与输入产物完全分离。
            if output.resolve().parent != output_root:
                raise ArtifactValidationError("输出目录解析到根目录之外")
            shutil.rmtree(output)
        work.rename(output)
    return manifest


def run_stage4_visualization(
    stage1_dir: str | Path, stage4_dir: str | Path, output_dir: str | Path,
    *, video_ids: Iterable[str] | None = None, limit: int | None = None,
    strict: bool = False, **options: Any,
) -> dict[str, Any]:
    """批量读取成功视频；与 Stage 3.5 一样记录独立失败及汇总。"""
    root, output = Path(stage4_dir).resolve(), Path(output_dir).resolve()
    _check_output(output, [Path(stage1_dir).resolve(), root])
    videos = root / "videos"
    if not videos.is_dir():
        raise ArtifactValidationError(f"Stage 4 videos 目录不存在: {videos}")
    available = sorted(p.name for p in videos.iterdir() if p.is_dir()
                       and not p.name.startswith(".") and (p / "_SUCCESS.json").is_file())
    requested = list(dict.fromkeys(str(v) for v in video_ids)) if video_ids is not None else available
    missing = sorted(set(requested) - set(available))
    if missing:
        raise ArtifactValidationError(f"Stage 4 视频没有成功产物: {', '.join(missing)}")
    if limit is not None and limit < 0:
        raise ArtifactValidationError("limit 不能为负数")
    results, failures = [], []
    summary = {"visualization": "stage4_subject_crop", "success_count": 0,
               "failure_count": 0, "results": results, "failures": failures}
    for video_id in requested[:limit]:
        try:
            results.append(visualize_stage4_video(stage1_dir, root, output, video_id, **options))
            summary["success_count"] += 1
        except Exception as error:
            failures.append({"video_id": video_id, "error_type": type(error).__name__,
                             "message": str(error), "traceback": traceback.format_exc()})
            summary["failure_count"] += 1
            if strict:
                write_json(output / "summary.json", summary)
                raise
    write_json(output / "summary.json", summary)
    return summary
