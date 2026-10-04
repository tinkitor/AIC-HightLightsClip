"""Encode sparse images on their real clock instead of compressing time."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from fractions import Fraction
from typing import Any, Sequence

from .exceptions import ArtifactValidationError, ExternalToolError


def encode_timed_images(paths: Sequence[Path], durations: Sequence[float],
                        output: Path, config: dict[str, Any] | None = None) -> None:
    config = config or {}
    if not paths or len(paths) != len(durations) or any(
        not math.isfinite(value) or value <= 0 for value in durations
    ):
        raise ArtifactValidationError("图像序列及持续时间非法")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame_list = output.with_suffix(".frames.txt")
    lines = []
    for path, duration in zip(paths, durations, strict=True):
        escaped = path.resolve().as_posix().replace("'", "'\\''")
        lines.extend([f"file '{escaped}'", "option framerate 1000000", f"duration {duration:.9f}"])
    # A one-microsecond terminal duplicate makes concat apply the final hold.
    escaped = paths[-1].resolve().as_posix().replace("'", "'\\''")
    lines.extend([f"file '{escaped}'", "option framerate 1000000"])
    frame_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
    command = [str(config.get("ffmpeg_bin", "ffmpeg")), "-hide_banner", "-loglevel", "error", "-y",
               "-f", "concat", "-safe", "0", "-i", str(frame_list), "-an",
               "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
               "-fps_mode", "vfr", "-enc_time_base", "1:1000000",
               "-c:v", str(config.get("codec", "libx264")),
               # B-frame DTS reordering can truncate MP4's reported duration
               # for irregular sparse gaps, despite correct display PTS.
               "-bf", "0",
               "-preset", str(config.get("preset", "veryfast")), "-crf", str(config.get("crf", 28)),
               "-pix_fmt", str(config.get("pixel_format", "yuv420p")), "-movflags", "+faststart",
               "-video_track_timescale", "1000000", "-movie_timescale", "1000000", str(output)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode or not output.is_file():
            raise ExternalToolError(f"PTS 视频编码失败: {result.stderr.strip()}")
        probe = subprocess.run([str(config.get("ffprobe_bin", "ffprobe")), "-v", "error",
                                "-select_streams", "v:0", "-show_entries",
                                "format=duration:frame=best_effort_timestamp_time", "-of", "json", str(output)],
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
        if probe.returncode:
            raise ExternalToolError(f"PTS 视频校验失败: {probe.stderr.strip()}")
        data = json.loads(probe.stdout)
        actual = [float(frame["best_effort_timestamp_time"]) for frame in data["frames"]]
        expected, position = [0.0], 0.0
        for duration in durations:
            position += duration
            expected.append(position)
        if (len(actual) != len(expected) or any(abs(a - b) > 0.002 for a, b in zip(actual, expected))
                or abs(float(data["format"]["duration"]) - position) > 0.002):
            raise ArtifactValidationError("编码后视频 PTS/时长与原窗口不一致，拒绝使用")
    except Exception:
        output.unlink(missing_ok=True)
        raise
    finally:
        frame_list.unlink(missing_ok=True)


def encode_constant_rate_images(paths: Sequence[Path], duration: float,
                                output: Path, config: dict[str, Any] | None = None) -> float:
    """CFR transport for processors that derive timestamps as frame / FPS.

    Callers choose the image for each evenly spaced playback instant from the
    source PTS. A rational FPS makes the entire window duration representable,
    including a fractional tail, without a terminal duplicate.
    """
    config = config or {}
    if not paths or not math.isfinite(duration) or duration <= 0:
        raise ArtifactValidationError("恒定帧率图像序列或时长非法")
    fps = Fraction(len(paths), 1) / Fraction(duration).limit_denominator(1_000_000)
    rate = f"{fps.numerator}/{fps.denominator}"
    output.parent.mkdir(parents=True, exist_ok=True)
    frame_list = output.with_suffix(".frames.txt")
    lines = []
    for path in paths:
        escaped = path.resolve().as_posix().replace("'", "'\\''")
        lines.extend([f"file '{escaped}'", f"option framerate {rate}", f"duration {1 / float(fps):.9f}"])
    frame_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
    command = [str(config.get("ffmpeg_bin", "ffmpeg")), "-hide_banner", "-loglevel", "error", "-y",
               "-f", "concat", "-safe", "0", "-i", str(frame_list), "-an",
               "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
               "-r", rate, "-fps_mode", "cfr", "-enc_time_base", f"{fps.denominator}:{fps.numerator}",
               "-c:v", str(config.get("codec", "libx264")), "-bf", "0",
               "-preset", str(config.get("preset", "veryfast")), "-crf", str(config.get("crf", 28)),
               "-pix_fmt", str(config.get("pixel_format", "yuv420p")), "-movflags", "+faststart",
               "-video_track_timescale", "1000000", "-movie_timescale", "1000000", str(output)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode or not output.is_file():
            raise ExternalToolError(f"恒定帧率视频编码失败: {result.stderr.strip()}")
        probe = subprocess.run([str(config.get("ffprobe_bin", "ffprobe")), "-v", "error",
                                "-select_streams", "v:0", "-show_entries",
                                "format=duration:stream=avg_frame_rate:frame=best_effort_timestamp_time",
                                "-of", "json", str(output)], capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
        if probe.returncode:
            raise ExternalToolError(f"恒定帧率视频校验失败: {probe.stderr.strip()}")
        data = json.loads(probe.stdout)
        actual = [float(frame["best_effort_timestamp_time"]) for frame in data["frames"]]
        actual_fps = float(Fraction(data["streams"][0]["avg_frame_rate"]))
        expected_fps = float(fps)
        if (len(actual) != len(paths) or any(abs(value - index / expected_fps) > 0.002
                                           for index, value in enumerate(actual))
                or abs(float(data["format"]["duration"]) - duration) > 0.002
                or abs(len(paths) / actual_fps - duration) > 0.002):
            raise ArtifactValidationError("编码后 CFR 的 PTS、FPS 或时长与原窗口不一致，拒绝使用")
        return actual_fps
    except Exception:
        output.unlink(missing_ok=True)
        raise
    finally:
        frame_list.unlink(missing_ok=True)
