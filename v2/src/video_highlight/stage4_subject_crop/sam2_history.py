"""Bound forward SAM2 inference history without resetting a scene or its IDs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def validate_history_limit(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value == 1:
        raise ValueError("tracking.history_max_frames 必须为 0（禁用）或至少为 2 的整数")
    return value


class SAM2HistoryLimiter:
    """Retain [current-max_frames+1, current] in the vendored per-object state.

    A surviving prediction becomes the conditioning seed only if every original
    conditioning frame expired. It already has encoded memory, so this neither
    runs an extra model pass nor moves an old seed to a fictitious frame number.
    Fully expired objects can be retired between propagation generators only.
    Input images and the application's final predictions are not tracking memory.
    """

    def __init__(self, max_frames: int = 240) -> None:
        self.max_frames = validate_history_limit(max_frames)
        self.stats = {"history_max_frames": max_frames, "pruned_entries": 0,
                      "reseeded_objects": 0, "retired_objects": 0,
                      "max_retained_frame_count": 0, "max_retained_frame_span": 0}

    def propagate(self, predictor: Any, state: dict[str, Any], *,
                  start_frame_idx: int, max_frame_num_to_track: int):
        """Prune before each forward pass and after each output is inserted."""
        stream = predictor.propagate_in_video(
            state, start_frame_idx=start_frame_idx,
            max_frame_num_to_track=max_frame_num_to_track, reverse=False,
        )
        try:
            end = min(state["num_frames"], start_frame_idx + max_frame_num_to_track + 1)
            for expected in range(start_frame_idx, end):
                self.prune(state, expected)
                try:
                    result = next(stream)
                except StopIteration as error:
                    raise RuntimeError("SAM2 传播在历史窗口结束前提前终止") from error
                if int(result[0]) != expected:
                    raise RuntimeError(f"SAM2 传播帧号异常: {result[0]} != {expected}")
                self.prune(state, expected)
                yield result
            # Let SAM2 finish its final yielded iteration (including tqdm and
            # generator cleanup), without advancing the history cutoff again.
            try:
                next(stream)
            except StopIteration:
                pass
            else:
                raise RuntimeError("SAM2 传播超出请求窗口")
        finally:
            stream.close()

    def prune(self, state: dict[str, Any], current: int,
              retire_object: Callable[[Any], None] | None = None) -> None:
        if not self.max_frames:
            return
        cutoff = max(0, current - self.max_frames + 1)
        retained: set[int] = set()

        def trim(mapping: dict[int, Any]) -> None:
            for frame in list(mapping):
                if frame < cutoff:
                    del mapping[frame]
                    self.stats["pruned_entries"] += 1
            retained.update(mapping)

        outputs_per_obj = state.get("output_dict_per_obj", {})
        temp_per_obj = state.get("temp_output_dict_per_obj", {})
        expired_ids = []
        for obj_idx, outputs in outputs_per_obj.items():
            temporary = temp_per_obj.get(obj_idx, {})
            for container in (outputs, temporary):
                for name in ("cond_frame_outputs", "non_cond_frame_outputs"):
                    trim(container.get(name, {}))
            cond = outputs["cond_frame_outputs"]
            if not cond and not temporary.get("cond_frame_outputs"):
                # A prediction within the window carries forward the object's
                # identity when its last human/grounding prompt becomes too old.
                source = outputs["non_cond_frame_outputs"]
                if source:
                    latest = max(source)
                    cond[latest] = source.pop(latest)
                    self.stats["reseeded_objects"] += 1
                elif temporary.get("non_cond_frame_outputs"):
                    source = temporary["non_cond_frame_outputs"]
                    latest = max(source)
                    temporary.setdefault("cond_frame_outputs", {})[latest] = source.pop(latest)
                    self.stats["reseeded_objects"] += 1
                else:
                    expired_ids.append(state["obj_idx_to_id"][obj_idx])

        for name in ("point_inputs_per_obj", "mask_inputs_per_obj", "frames_tracked_per_obj"):
            for mapping in state.get(name, {}).values():
                trim(mapping)
        trim(state.get("cached_features", {}))
        if expired_ids and retire_object is None:
            raise RuntimeError("SAM2 历史已过期的对象只能在传播窗口之间移除")
        for obj_id in expired_ids:
            retire_object(obj_id)
            self.stats["retired_objects"] += 1
        self.stats["max_retained_frame_count"] = max(self.stats["max_retained_frame_count"], len(retained))
        span = max(retained) - min(retained) + 1 if retained else 0
        self.stats["max_retained_frame_span"] = max(self.stats["max_retained_frame_span"], span)
