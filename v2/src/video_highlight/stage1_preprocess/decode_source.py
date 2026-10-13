"""为 OpenCV 提供保留原始像素和时间表的临时兼容输入。"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from video_highlight.common.exceptions import ArtifactValidationError, ExternalToolError
from video_highlight.common.frame_timeline import FrameTimeline, probe_frame_timeline

from .video_probe import probe_video


@contextmanager
def compatible_decode_source(
    video_path: str | Path,
    metadata: dict[str, Any],
    timeline: FrameTimeline,
    work_dir: str | Path,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> Iterator[Path]:
    """仅处理缺少完整色彩描述的 Log 标记，普通视频直接使用原输入。

    视频 97 的 H.264 YUV 像素可正常解码，但 log316 且缺少矩阵/原色描述
    会使新版 OpenCV 的 swscale 转换失败，甚至返回假成功。对这一类输入，
    通过 FFmpeg stream copy 在临时文件中将传递标记改为 BT.709；这不是
    Log 到 BT.709 的像素转换，不会重新编码，也不修改原文件。真正具有
    完整色彩描述的 Log 视频不在此兼容规则内。

    镜头检测和粗采样必须共用此输入，帧号和时间仍以原视频 PTS 为准。
    """
    source = Path(video_path).resolve()
    transfer = metadata.get("color_transfer")
    unspecified = {None, "unknown", "unspecified", "reserved"}
    needs_compatibility = (
        transfer in {"log100", "log316"}
        and metadata.get("color_space") in unspecified
        and metadata.get("color_primaries") in unspecified
    )
    if not needs_compatibility:
        yield source
        return

    filters = {"h264": "h264_metadata", "hevc": "hevc_metadata"}
    codec = metadata.get("video_codec")
    if codec not in filters:
        raise ArtifactValidationError(
            f"无法无损修正 {codec!r} 的 {transfer} 色彩标记: {source}"
        )
    logging.getLogger(__name__).warning(
        "Stage 1 色彩兼容回退: %s, %s -> bt709（FFmpeg stream copy）", source, transfer
    )
    with tempfile.TemporaryDirectory(prefix=".decode_", dir=work_dir) as temporary:
        compatible = Path(temporary) / "compatible.mp4"
        command = [
            ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-copyts", "-i", str(source), "-map", "0:v:0", "-an", "-sn", "-dn",
            "-c:v", "copy", "-bsf:v", f"{filters[codec]}=transfer_characteristics=1",
            "-color_trc", "bt709", "-avoid_negative_ts", "disabled", str(compatible),
        ]
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, encoding="utf-8", errors="replace"
            )
        except OSError as error:
            raise ExternalToolError(f"无法启动 FFmpeg 色彩兼容回退: {error}") from error
        if result.returncode:
            raise ExternalToolError(f"FFmpeg 色彩兼容回退失败: {result.stderr.strip()[-2000:]}")
        corrected = probe_video(str(metadata["video_id"]), compatible, ffprobe_bin, compute_sha256=False)
        if corrected.get("color_transfer") != "bt709":
            raise ArtifactValidationError("FFmpeg 未正确更新临时视频的色彩传递标记")
        for key in ("width", "height", "rotation", "pixel_format"):
            if corrected[key] != metadata[key]:
                raise ArtifactValidationError(f"色彩兼容回退改变了视频属性: {key}")
        corrected_timeline = probe_frame_timeline(compatible, corrected["duration_sec"], ffprobe_bin)
        if (corrected_timeline.frame_count != timeline.frame_count
                or not np.allclose(corrected_timeline.boundaries_sec, timeline.boundaries_sec,
                                   rtol=0, atol=1e-6)):
            raise ArtifactValidationError("色彩兼容回退改变了原视频帧数或 PTS 时间表")
        metadata["decode_compatibility"] = {
            "method": "ffmpeg_stream_copy",
            "reason": "log_transfer_with_unspecified_colors",
            "original_color_transfer": transfer,
            "effective_color_transfer": "bt709",
            "reencoded": False,
            "frame_timeline_verified": True,
        }
        yield compatible
