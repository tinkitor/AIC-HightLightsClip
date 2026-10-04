"""构建 OpenAI 兼容接口所需的视频 URL 或 Base64 data URL。"""

from __future__ import annotations

import base64
from bisect import bisect_right
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

from video_highlight.common.exceptions import ArtifactValidationError
from video_highlight.common.timed_video import encode_constant_rate_images

from .segment_loader import LoadedSegment


@dataclass(frozen=True, slots=True)
class PreparedVideoPayload:
    content_item: dict[str, Any]
    descriptor: dict[str, Any]
    media_io_kwargs: dict[str, Any] = field(default_factory=dict)


def transport_version(config: dict[str, Any]) -> str:
    return str(config.get("mode", "jpeg_sequence")).lower() + ".pts.v2"


def _jpeg_sequence(segment: LoadedSegment, config: dict[str, Any]) -> PreparedVideoPayload:
    """Send each selected JPEG once, using integer PTS ticks as frame indices.

    Qwen computes seconds as frames_indices / metadata.fps. Here those fields
    describe a virtual microsecond clock, not decoded frame ordinals or the
    sampling density. Both loader and HF sampling must stay disabled.
    """
    from io import BytesIO
    from PIL import Image

    frame_durations(segment)  # validate order, count and window boundaries
    offsets = [float(row["timestamp_sec"]) - segment.start_sec for row in segment.samples]
    clock_hz = 1_000_000
    ticks = [round(max(0.0, offset) * clock_hz) for offset in offsets]
    if any(right <= left for left, right in zip(ticks, ticks[1:])):
        raise ArtifactValidationError("采样帧 PTS 在微秒时间轴上重合")
    parts: list[str] = []
    dimensions = None
    max_bytes = int(float(config.get("max_payload_mib", 64.0)) * 1024 * 1024)
    wire_size = len("data:video/jpeg;base64,")
    for path in segment.frame_paths:
        data = path.read_bytes()
        wire_size += 4 * ((len(data) + 2) // 3) + (1 if parts else 0)
        if wire_size > max_bytes:
            raise ArtifactValidationError(f"JPEG 序列请求超过 max_payload_mib={config.get('max_payload_mib', 64.0)}")
        try:
            with Image.open(BytesIO(data)) as image:
                if image.format != "JPEG":
                    raise ValueError("不是 JPEG 图片")
                size = image.size
                image.verify()
        except Exception as error:
            raise ArtifactValidationError(f"无效 JPEG 采样帧 {path}: {error}") from error
        if dimensions is not None and size != dimensions:
            raise ArtifactValidationError("JPEG 序列的图片尺寸不一致，无法在 vLLM 中堆叠")
        dimensions = size
        parts.append(base64.b64encode(data).decode("ascii"))
    video_kwargs = {
        "num_frames": -1,  # vLLM otherwise truncates JPEG sequences to 32 frames
        "fps": float(clock_hz),
        "frames_indices": ticks,
        "total_num_frames": max(len(parts), math.ceil(segment.duration_sec * clock_hz), ticks[-1] + 1),
        "duration": segment.duration_sec,
        "do_sample_frames": False,
    }
    return PreparedVideoPayload(
        content_item={"type": "video_url", "video_url": {"url": "data:video/jpeg;base64," + ",".join(parts)}},
        descriptor={
            "mode": "jpeg_sequence",
            "transport_version": transport_version(config),
            "frame_count": len(parts),
            "encoded_frame_count": len(parts),
            "encoded_source_sample_ids": [row["sample_id"] for row in segment.samples],
            "timestamp_mode": "source_pts_integer_clock",
            "timestamp_clock_hz": clock_hz,
            "timestamp_ticks": ticks,
            "frame_offsets_sec": offsets,
            "window_duration_sec": segment.duration_sec,
            "payload_size_bytes": wire_size,
        },
        media_io_kwargs={"video": video_kwargs},
    )


def _format_url(template: str, segment: LoadedSegment) -> str:
    source_path = str(segment.metadata.get("source_path", ""))
    values = {
        "video_id": segment.video_id,
        "video_id_urlencoded": quote(segment.video_id, safe=""),
        "segment_id": segment.segment_id,
        "start_sec": f"{segment.start_sec:.3f}",
        "end_sec": f"{segment.end_sec:.3f}",
        "start_ms": int(round(segment.start_sec * 1000)),
        "end_ms": int(round(segment.end_sec * 1000)),
        "source_name": Path(source_path).name,
        "source_path": source_path,
    }
    try:
        return template.format_map(values)
    except KeyError as error:
        raise ArtifactValidationError(f"video_input.url_template 包含未知占位符: {error}") from error


def frame_durations(segment: LoadedSegment) -> list[float]:
    """Hold selected images on the original window clock, even after capping.

    The first selected image also fills the short gap before the first sample.
    The last image stays visible until the window's true end.
    """
    if not segment.samples or len(segment.samples) != len(segment.frame_paths):
        raise ArtifactValidationError("视频帧与采样时间表不匹配")
    duration = segment.end_sec - segment.start_sec
    times = [float(row["timestamp_sec"]) - segment.start_sec for row in segment.samples]
    if (not math.isfinite(duration) or duration <= 0
            or any(not math.isfinite(t) or t < -1e-6 or t >= duration + 1e-6 for t in times)
            or any(right <= left for left, right in zip(times, times[1:]))):
        raise ArtifactValidationError("Stage 2 视频采样时间轴非法")
    times[0] = 0.0
    ends = times[1:] + [duration]
    durations = [end - start for start, end in zip(times, ends)]
    if any(value <= 0 for value in durations):
        raise ArtifactValidationError("Stage 2 视频帧持续时间必须为正数")
    return durations


def _encode_frames(segment: LoadedSegment, config: dict[str, Any], cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    output = cache_dir / f"segment_{segment.segment_id:06d}.mp4"
    fps = float(config.get("fps", 2.0))
    if not math.isfinite(fps) or fps <= 0:
        raise ArtifactValidationError("video_input.fps 必须大于 0")
    indices, _ = playback_plan(segment, fps)
    if len(set(indices)) != len(segment.samples):
        raise ArtifactValidationError(
            "CFR MP4 时间网格会遗漏已选图片，请改用 video_input.mode=jpeg_sequence"
        )
    paths = [segment.frame_paths[index] for index in indices]
    encode_constant_rate_images(paths, segment.duration_sec, output, config)
    return output


def playback_plan(segment: LoadedSegment, nominal_fps: float) -> tuple[list[int], float]:
    """Expand held source samples onto a full-duration constant-rate clock."""
    frame_durations(segment)  # validate the sparse source clock first
    if not math.isfinite(nominal_fps) or nominal_fps <= 0:
        raise ArtifactValidationError("video_input.fps 必须大于 0")
    count = max(1, math.ceil(segment.duration_sec * nominal_fps - 1e-9))
    fps = count / segment.duration_sec
    offsets = [0.0] + [float(sample["timestamp_sec"]) - segment.start_sec for sample in segment.samples[1:]]
    indices = [max(0, bisect_right(offsets, frame / fps + 1e-9) - 1) for frame in range(count)]
    return indices, fps


def prepare_video_payload(
    segment: LoadedSegment,
    config: dict[str, Any],
    cache_dir: str | Path,
) -> PreparedVideoPayload:
    """根据配置返回可直接放入 messages.content 的 video_url 项。"""
    mode = str(config.get("mode", "jpeg_sequence")).lower()
    if mode == "jpeg_sequence":
        return _jpeg_sequence(segment, config)
    if mode == "url":
        template = str(config.get("url_template", "")).strip()
        if not template:
            raise ArtifactValidationError("video_input.mode=url 时必须配置 url_template")
        url = _format_url(template, segment)
        scheme = urlparse(url).scheme.lower()
        allowed = {str(value).lower() for value in config.get("allowed_url_schemes", ["http", "https"])}
        if scheme not in allowed:
            raise ArtifactValidationError(f"视频 URL scheme={scheme!r} 不在允许列表 {sorted(allowed)} 中")
        item: dict[str, Any] = {"type": "video_url", "video_url": {"url": url}}
        if bool(config.get("include_time_range_fields", False)):
            # 仅在当前 vLLM/Qwen 媒体解析器明确支持时启用；标准 OpenAI 字段不保证处理该范围。
            item["video_start"] = segment.start_sec
            item["video_end"] = segment.end_sec
        return PreparedVideoPayload(
            content_item=item,
            descriptor={"mode": "url", "url": url, "frame_count": len(segment.frame_paths)},
        )

    if mode != "data_url":
        raise ArtifactValidationError(f"未知 video_input.mode: {mode}")
    encoded = _encode_frames(segment, config, Path(cache_dir))
    size_bytes = encoded.stat().st_size
    max_bytes = int(float(config.get("max_payload_mib", 64.0)) * 1024 * 1024)
    if size_bytes > max_bytes:
        encoded.unlink(missing_ok=True)
        raise ArtifactValidationError(
            f"编码视频 {size_bytes / 1024 / 1024:.2f} MiB 超过 max_payload_mib={max_bytes / 1024 / 1024:.2f}"
        )
    data_url = "data:video/mp4;base64," + base64.b64encode(encoded.read_bytes()).decode("ascii")
    playback_indices, playback_fps = playback_plan(segment, float(config.get("fps", 2.0)))
    descriptor = {
        "mode": "data_url",
        "encoded_size_bytes": size_bytes,
        "frame_count": len(segment.frame_paths),
        "nominal_sample_fps": float(config.get("fps", 2.0)),
        "encoded_frame_count": len(playback_indices),
        "fps": playback_fps,
        "encoded_source_sample_ids": [segment.samples[index]["sample_id"] for index in playback_indices],
        "timestamp_mode": "source_pts_resampled_cfr",
        "window_duration_sec": segment.end_sec - segment.start_sec,
        "frame_offsets_sec": [0.0] + [float(row["timestamp_sec"]) - segment.start_sec for row in segment.samples[1:]],
        "encoded_file": str(encoded) if config.get("keep_encoded_video", False) else None,
    }
    if not bool(config.get("keep_encoded_video", False)):
        encoded.unlink(missing_ok=True)
    return PreparedVideoPayload(
        content_item={"type": "video_url", "video_url": {"url": data_url}},
        descriptor=descriptor,
    )
