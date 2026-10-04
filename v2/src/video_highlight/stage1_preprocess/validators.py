"""Stage 1 索引和持久化产物校验。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from video_highlight.common.exceptions import ArtifactValidationError
from video_highlight.common.atomic_io import read_jsonl
from video_highlight.common.frame_timeline import TIMELINE_FILE, attach_frame_timeline


def validate_index_rows(rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ArtifactValidationError("输入索引为空")
    seen: set[str] = set()
    for row in rows:
        if "video_id" not in row:
            raise ArtifactValidationError("索引记录缺少 video_id")
        video_id = str(row["video_id"])
        if video_id in seen:
            raise ArtifactValidationError(f"索引存在重复 video_id: {video_id}")
        seen.add(video_id)


def validate_stage1_artifacts(video_dir: str | Path, has_audio: bool, audio_enabled: bool) -> dict[str, int]:
    root = Path(video_dir)
    required = ["metadata.json", "scenes.jsonl", "segments.jsonl", "sample_map.jsonl", TIMELINE_FILE]
    missing = [name for name in required if not (root / name).is_file()]
    images = list((root / "coarse_frames").glob("*.jpg"))
    if not images:
        missing.append("coarse_frames/*.jpg")
    if has_audio and audio_enabled and not (root / "audio.wav").is_file():
        missing.append("audio.wav")
    if missing:
        raise ArtifactValidationError(f"Stage 1 缺少产物: {', '.join(missing)}")
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8-sig"))
    timeline = attach_frame_timeline(metadata, root)
    scenes = read_jsonl(root / "scenes.jsonl")
    previous_end = 0
    for scene in scenes:
        start, end = int(scene["start_frame"]), int(scene["end_frame"])
        if start != previous_end or not start < end <= timeline.frame_count:
            raise ArtifactValidationError("Stage 1 镜头帧边界不连续或越界")
        for edge in ("start", "end"):
            if abs(float(scene[f"{edge}_sec"]) - timeline.frame_time(int(scene[f"{edge}_frame"]))) > 1e-6:
                raise ArtifactValidationError("Stage 1 镜头秒边界与 PTS 不一致")
        previous_end = end
    if previous_end != timeline.frame_count:
        raise ArtifactValidationError("Stage 1 镜头未覆盖完整视频")
    samples = read_jsonl(root / "sample_map.jsonl")
    if len(samples) != len(images):
        raise ArtifactValidationError("Stage 1 采样索引与图像数量不一致")
    previous_frame = -1
    scene_by_id = {int(scene["scene_id"]): scene for scene in scenes}
    for sample in samples:
        frame = int(sample["original_frame"])
        if not previous_frame < frame < timeline.frame_count:
            raise ArtifactValidationError("Stage 1 采样帧号未严格递增或越界")
        if abs(float(sample["timestamp_sec"]) - timeline.frame_time(frame)) > 1e-6:
            raise ArtifactValidationError("Stage 1 采样时间戳与 PTS 不一致")
        scene = scene_by_id.get(int(sample["scene_id"]))
        if scene is None or not int(scene["start_frame"]) <= frame < int(scene["end_frame"]):
            raise ArtifactValidationError("Stage 1 采样镜头归属错误")
        if not (root / sample["image_path"]).is_file():
            raise ArtifactValidationError("Stage 1 采样图像缺失")
        previous_frame = frame
    return {"sample_images": len(images)}
