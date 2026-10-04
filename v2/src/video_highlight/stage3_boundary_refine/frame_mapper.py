"""秒级/精细采样边界到原始视频半开帧区间的确定性映射。"""

from __future__ import annotations

from typing import Any
from video_highlight.common.frame_timeline import timeline_from_metadata

from .boundary_decoder import BoundaryDecision
from .candidate_decoder import DecodedCandidate


def map_passthrough(candidate: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    """不改变 Stage 2 秒边界，只补充 Stage 3 必需的原始帧坐标。"""

    timeline = timeline_from_metadata(metadata)
    frame_count = timeline.frame_count
    start_sec = float(candidate["start_sec"])
    end_sec = float(candidate["end_sec"])
    start_frame = timeline.floor_frame(start_sec)
    end_frame = max(start_frame + 1, min(frame_count, timeline.ceil_frame(end_sec)))
    return {
        "start_sec": start_sec,
        "end_sec": end_sec,
        "start_frame": start_frame,
        "end_frame": end_frame,
    }


def map_refined(
    decoded: DecodedCandidate,
    decision: BoundaryDecision,
    candidate: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    timeline = timeline_from_metadata(metadata)
    frame_count = timeline.frame_count
    start_frame = int(decoded.frame_indices[decision.start_index])
    # The decision includes the final sampled bin. Its end is a time boundary,
    # not a constant number of original frames on a VFR source.
    next_index = decision.end_index + 1
    end_sec = (float(decoded.timestamps_sec[next_index]) if next_index < len(decoded.timestamps_sec)
               else float(decoded.timestamps_sec[decision.end_index]) + 1.0 / decoded.sample_fps)
    end_sec = min(float(candidate["end_sec"]), timeline.duration_sec, end_sec)
    end_frame = timeline.ceil_frame(end_sec)
    start_frame = max(0, min(frame_count - 1, start_frame))
    end_frame = max(start_frame + 1, min(frame_count, end_frame))
    return {
        "start_sec": max(float(candidate["start_sec"]), float(decoded.timestamps_sec[decision.start_index])),
        "end_sec": end_sec,
        "start_frame": start_frame,
        "end_frame": end_frame,
    }
