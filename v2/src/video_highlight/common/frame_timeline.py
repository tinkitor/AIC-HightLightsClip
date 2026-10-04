"""Source presentation timestamps, shared by every temporal stage.

Frame indices are in presentation/decode order. Times are seconds relative to
the first displayed video frame. The final boundary is the end of the last
frame, so [start_frame, end_frame) also works at EOF.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .exceptions import ArtifactValidationError, ExternalToolError

TIMELINE_FILE = "frame_timeline.npz"
TIMELINE_VERSION = "pts.v1"


@dataclass(frozen=True)
class FrameTimeline:
    boundaries_sec: np.ndarray
    origin_sec: float = 0.0

    def __post_init__(self) -> None:
        times = np.asarray(self.boundaries_sec, dtype=np.float64).copy()
        if (times.ndim != 1 or len(times) < 2 or not np.all(np.isfinite(times))
                or abs(float(times[0])) > 1e-8 or np.any(np.diff(times) <= 0)
                or not math.isfinite(self.origin_sec)):
            raise ArtifactValidationError("原视频 PTS 必须从 0 开始、有限且严格递增，并包含最后一帧结束边界")
        times.setflags(write=False)
        object.__setattr__(self, "boundaries_sec", times)

    @property
    def frame_count(self) -> int:
        return len(self.boundaries_sec) - 1

    @property
    def duration_sec(self) -> float:
        return float(self.boundaries_sec[-1])

    def frame_time(self, frame: int) -> float:
        if not 0 <= frame <= self.frame_count:
            raise ArtifactValidationError(f"PTS 帧号越界: {frame}")
        return float(self.boundaries_sec[frame])

    def floor_frame(self, seconds: float) -> int:
        """Frame whose display interval contains seconds (inclusive start)."""
        if not math.isfinite(seconds):
            raise ArtifactValidationError("秒数必须为有限数")
        return max(0, min(self.frame_count - 1, int(np.searchsorted(
            self.boundaries_sec, seconds + 1e-9, side="right")) - 1))

    def ceil_frame(self, seconds: float) -> int:
        """First boundary at/after seconds; may return the exclusive EOF index."""
        if not math.isfinite(seconds):
            raise ArtifactValidationError("秒数必须为有限数")
        return max(0, min(self.frame_count, int(np.searchsorted(
            self.boundaries_sec, seconds - 1e-9, side="left"))))

    def sample_frames(self, start: int, end: int, fps: float) -> list[int]:
        if not 0 <= start < end <= self.frame_count or not math.isfinite(fps) or fps <= 0:
            raise ArtifactValidationError("非法 PTS 采样区间或采样率")
        origin, limit = self.frame_time(start), self.frame_time(end)
        frames: list[int] = []
        index = 0
        while origin + index / fps < limit - 1e-9:
            frame = self.ceil_frame(origin + index / fps)
            if frame >= end:
                break
            if not frames or frame != frames[-1]:
                frames.append(frame)
            index += 1
        return frames

    def interpolation_fraction(self, frame: int, left: int, right: int) -> float:
        if right <= left:
            return 0.0
        return max(0.0, min(1.0, (self.frame_time(frame) - self.frame_time(left))
                            / (self.frame_time(right) - self.frame_time(left))))

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.tmp")
        try:
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, boundaries_sec=self.boundaries_sec,
                                    origin_sec=np.asarray(self.origin_sec), version=TIMELINE_VERSION)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> FrameTimeline:
        try:
            with np.load(path, allow_pickle=False) as data:
                if str(data["version"].item()) != TIMELINE_VERSION:
                    raise ArtifactValidationError("不支持的 PTS 时间表版本")
                return cls(data["boundaries_sec"], float(data["origin_sec"].item()))
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as error:
            raise ArtifactValidationError(f"无法读取 PTS 时间表: {path}: {error}") from error


def probe_frame_timeline(video_path: str | Path, duration_sec: float,
                         ffprobe_bin: str = "ffprobe") -> FrameTimeline:
    command = [ffprobe_bin, "-v", "error", "-select_streams", "v:0", "-show_frames",
               "-show_entries", "frame=best_effort_timestamp_time,duration_time,pkt_duration_time",
               "-of", "json", str(video_path)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    except OSError as error:
        raise ExternalToolError(f"无法启动 FFprobe: {error}") from error
    if result.returncode:
        raise ExternalToolError(f"FFprobe PTS 读取失败: {result.stderr.strip()}")
    try:
        frames = json.loads(result.stdout)["frames"]
        pts = np.asarray([float(frame["best_effort_timestamp_time"]) for frame in frames], dtype=np.float64)
        if not len(pts):
            raise ValueError("没有可用帧")
        origin = float(pts[0])
        times = pts - origin
        # Prefer the last frame's recorded duration. Stream duration is the
        # fallback, never frame_count / average_fps (invalid for VFR).
        last_duration = float(frames[-1].get("duration_time") or frames[-1].get("pkt_duration_time") or 0)
        end = float(times[-1]) + last_duration if last_duration > 0 else float(duration_sec)
        if not math.isfinite(end) or end <= times[-1]:
            raise ValueError("缺少最后一帧的有效结束时间")
        return FrameTimeline(np.append(times, end), origin)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ArtifactValidationError(f"原视频缺少可靠的逐帧 PTS: {video_path}: {error}") from error


def attach_frame_timeline(metadata: dict[str, Any], video_dir: str | Path) -> FrameTimeline:
    """Require a persisted Stage 1 timeline, including in skip/center modes."""
    root = Path(video_dir).resolve()
    path = (root / str(metadata.get("frame_timeline_file", TIMELINE_FILE))).resolve()
    if path.parent != root or not path.is_file():
        raise ArtifactValidationError(f"Stage 1 缺少 PTS 时间表，请重跑 Stage 1（旧目录使用 --overwrite）: {root}")
    timeline = FrameTimeline.load(path)
    if timeline.frame_count != int(metadata["frame_count"]):
        raise ArtifactValidationError("PTS 时间表帧数与 metadata.frame_count 不一致")
    if abs(timeline.duration_sec - float(metadata["duration_sec"])) > 1e-6:
        raise ArtifactValidationError("PTS 时间表结束边界与 metadata.duration_sec 不一致")
    metadata["_frame_timeline"] = timeline
    return timeline


def timeline_from_metadata(metadata: dict[str, Any]) -> FrameTimeline:
    timeline = metadata.get("_frame_timeline")
    if not isinstance(timeline, FrameTimeline):
        raise ArtifactValidationError("未加载原视频 PTS 时间表；禁止用平均 FPS 替代")
    return timeline


def require_pts_success(video_dir: str | Path) -> None:
    """Fence old successful outputs from resume and downstream readers."""
    path = Path(video_dir) / "_SUCCESS.json"
    record = json.loads(path.read_text(encoding="utf-8-sig"))
    if record.get("timebase_version") != TIMELINE_VERSION:
        raise ArtifactValidationError(f"旧产物未使用 PTS 时间轴，请重跑该阶段（使用 --overwrite）: {video_dir}")
