"""Validate visual event facts and select existing events without remapping time.

This module performs no I/O or model calls. The visual response is parsed once;
local and global selection reuse its mapped candidates. Generation settings,
score fusion, candidate merging and boundary refinement remain caller-owned.
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from typing import Any

from video_highlight.common.exceptions import ArtifactValidationError
from video_highlight.common.frame_timeline import timeline_from_metadata
from video_highlight.contracts.schema_versions import STAGE2_SCHEMA_VERSION

from .prompt_builder import OUTPUT_SCHEMA_OPENAI, build_prompts
from .response_parser import ResponseParseError, _balanced_json_object, parse_response
from .segment_loader import LoadedSegment

EVENT_CATALOG_VERSION = "stage2.event_catalog.v1"
# Retain the explicit schema alias for callers that inspect saved catalogs.
CATALOG_SCHEMA_VERSION = EVENT_CATALOG_VERSION
_CANDIDATE_FIELDS = tuple(
    OUTPUT_SCHEMA_OPENAI["json_schema"]["schema"]["properties"]["candidates"]["items"]["required"]
)
_EVENT_FIELDS = (*_CANDIDATE_FIELDS, "event_id", "peak_index", "observed_result", "uncertainty")


def _object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ResponseParseError(f"JSON 包含重复字段: {key}")
        result[key] = value
    return result


def _json_object(text: str) -> dict[str, Any]:
    try:
        result = json.loads(_balanced_json_object(text), object_pairs_hook=_object_pairs)
    except (TypeError, ValueError) as error:
        raise ResponseParseError(f"事件响应 JSON 解析失败: {error}") from error
    if not isinstance(result, dict):
        raise ResponseParseError("事件响应根节点必须是对象")
    return result


def _exact_fields(value: Any, fields: tuple[str, ...], name: str) -> None:
    if not isinstance(value, dict):
        raise ResponseParseError(f"{name} 必须是对象")
    missing = set(fields) - value.keys()
    unknown = value.keys() - set(fields)
    if missing or unknown:
        raise ResponseParseError(f"{name} 字段不合法: 缺少 {sorted(missing)}, 未知 {sorted(unknown)}")


def _text(value: Any, name: str, limit: int, *, nullable: bool = False) -> str | None:
    if nullable and value is None:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ResponseParseError(f"{name} 必须是长度 1..{limit} 的非空字符串" + ("或 null" if nullable else ""))
    return value.strip()


def _event_id(value: Any, name: str) -> str:
    result = _text(value, name, 40)
    if result != value:
        raise ResponseParseError(f"{name} 不得含首尾空白")
    return result  # type: ignore[return-value]


def _global_id(segment_id: int, event_id: str) -> str:
    # Segment IDs are video-local; callers must not combine multiple videos.
    return f"segment:{segment_id}:event:{event_id}"


def _selected_ids(value: Any, allowed: set[str], name: str) -> list[str]:
    if not isinstance(value, list):
        raise ResponseParseError(f"{name} 必须是数组")
    if any(not isinstance(item, str) for item in value):
        raise ResponseParseError(f"{name} 只允许字符串 ID")
    if len(set(value)) != len(value):
        raise ResponseParseError(f"{name} 包含重复 ID")
    unknown = set(value) - allowed
    if unknown:
        raise ResponseParseError(f"{name} 引用了未知事件: {sorted(unknown)}")
    return list(value)


def event_catalog_schema_for_segment(segment: LoadedSegment) -> dict[str, Any]:
    """Strict visual-response schema; no artificial cap on event count."""
    candidate = deepcopy(
        OUTPUT_SCHEMA_OPENAI["json_schema"]["schema"]["properties"]["candidates"]["items"]
    )
    props = candidate["properties"]
    props.update({
        "event_id": {"type": "string", "minLength": 1, "maxLength": 40},
        "peak_index": {"type": "integer", "description": "事件最有辨识度的证据图序号，必须在起止序号内"},
        "observed_result": {"type": "string", "minLength": 1, "maxLength": 100,
                            "description": "实际可见的直接结果；未见结果时明确写未见，不补想象"},
        "uncertainty": {"type": ["string", "null"], "minLength": 1, "maxLength": 100},
    })
    for field in ("summary", "reason", "subject"):
        props[field]["minLength"] = 1
    for field in ("start_index", "end_index", "peak_index"):
        props[field]["enum"] = list(range(len(segment.samples)))
    candidate["required"] = list(_EVENT_FIELDS)
    return {"type": "json_schema", "json_schema": {"name": "video_event_catalog", "schema": {
        "type": "object", "properties": {
            "events": {"type": "array", "items": candidate},
            # The deployed vLLM grammar backend rejects uniqueItems. Enforce
            # uniqueness in _selected_ids after generation instead.
            "local_recommendations": {"type": "array", "items": {"type": "string"}},
        }, "required": ["events", "local_recommendations"], "additionalProperties": False,
    }}}


def _prompt_value(config: dict[str, Any], key: str) -> str:
    value = config.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ArtifactValidationError(f"事件提示配置缺少非空字符串: {key}")
    return value


def build_catalog_prompts(
    segment: LoadedSegment, context: dict[str, Any], prompt_config: dict[str, Any], visual_fps: float,
) -> tuple[str, str]:
    """Use the existing visual input timeline and audio formatting unchanged."""
    return build_prompts(segment, context, {
        "system_prompt": _prompt_value(prompt_config, "catalog_system_prompt"),
        "user_template": _prompt_value(prompt_config, "catalog_user_template"),
    }, visual_fps)


def parse_event_catalog(text: str, segment: LoadedSegment, config: dict[str, Any]) -> dict[str, Any]:
    """Keep all facts and map every event through the original Stage 2 parser."""
    payload = _json_object(text)
    _exact_fields(payload, ("events", "local_recommendations"), "catalog")
    if not isinstance(payload["events"], list):
        raise ResponseParseError("events 必须是数组")
    events: list[dict[str, Any]] = []
    ids: set[str] = set()
    for index, item in enumerate(payload["events"]):
        name = f"events[{index}]"
        _exact_fields(item, _EVENT_FIELDS, name)
        event_id = _event_id(item["event_id"], f"{name}.event_id")
        if event_id in ids:
            raise ResponseParseError(f"重复 event_id: {event_id}")
        ids.add(event_id)
        item = deepcopy(item)
        for field, limit in (("summary", 80), ("reason", 100), ("observed_result", 100)):
            item[field] = _text(item[field], f"{name}.{field}", limit)
        for field, limit in (("subject", 40), ("uncertainty", 100)):
            item[field] = _text(item[field], f"{name}.{field}", limit, nullable=True)
        for field in ("highlight_score", "completeness_score"):
            value = item[field]
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ResponseParseError(f"{name}.{field} 必须是 [0,1] 内有限数，不能为布尔值")
        for field in ("start_index", "end_index", "peak_index"):
            value = item[field]
            if type(value) is not int or not 0 <= value < len(segment.samples):
                raise ResponseParseError(f"{name}.{field} 必须是合法输入图整数序号，不能为布尔值")
        if not item["start_index"] <= item["peak_index"] <= item["end_index"]:
            raise ResponseParseError(f"{name} 必须满足 start_index <= peak_index <= end_index")
        events.append(item)
    selected = _selected_ids(payload["local_recommendations"], ids, "local_recommendations")
    # Only the original parser performs endpoint-to-PTS conversion. Unselected
    # events are also mapped and retained for the subsequent text-only decision.
    analysis = parse_response(json.dumps({
        "has_highlight": bool(events),
        "candidates": [{field: event[field] for field in _CANDIDATE_FIELDS} for event in events],
    }, ensure_ascii=False), segment, config)
    timeline = timeline_from_metadata(segment.metadata)
    for event, candidate in zip(events, analysis["candidates"]):
        sample = segment.samples[event["peak_index"]]
        event.update(
            global_event_id=_global_id(segment.segment_id, event["event_id"]),
            peak_frame=int(sample["original_frame"]),
            peak_pts_sec=timeline.frame_time(int(sample["original_frame"])),
            peak_sample_id=int(sample["sample_id"]),
            candidate=candidate,
        )
    return {
        "schema_version": CATALOG_SCHEMA_VERSION, "video_id": segment.video_id,
        "segment_id": segment.segment_id, "segment_start_sec": segment.start_sec,
        "segment_end_sec": segment.end_sec, "events": events,
        "local_recommendations": selected,
        "local_global_recommendations": [_global_id(segment.segment_id, event_id) for event_id in selected],
    }


def _catalog_index(catalogs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    videos: set[str] = set()
    segments: set[int] = set()
    for catalog in catalogs:
        if catalog.get("schema_version") != CATALOG_SCHEMA_VERSION:
            raise ResponseParseError("事件表 schema_version 不匹配")
        videos.add(catalog["video_id"])
        if len(videos) > 1:
            raise ResponseParseError("全局选择不能混合不同视频的事件表")
        segment_id = catalog["segment_id"]
        if segment_id in segments:
            raise ResponseParseError(f"重复 segment_id: {segment_id}")
        segments.add(segment_id)
        for event in catalog["events"]:
            global_id = event["global_event_id"]
            if global_id != _global_id(segment_id, event["event_id"]):
                raise ResponseParseError("global_event_id 与程序生成的窗口/事件 ID 不匹配")
            if global_id in result:
                raise ResponseParseError(f"重复 global_event_id: {global_id}")
            result[global_id] = event
    return result


def catalog_to_analysis(
    catalog: dict[str, Any], selected_global_event_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Select unchanged candidates from one catalog; reject IDs from elsewhere."""
    index = _catalog_index([catalog])
    selected = _selected_ids(
        catalog["local_global_recommendations"] if selected_global_event_ids is None else selected_global_event_ids,
        set(index), "selected_event_ids",
    )
    chosen = set(selected)
    return {
        "schema_version": STAGE2_SCHEMA_VERSION,
        **{key: catalog[key] for key in ("video_id", "segment_id", "segment_start_sec", "segment_end_sec")},
        "has_highlight": bool(chosen),
        "candidates": [deepcopy(event["candidate"]) for event in catalog["events"]
                       if event["global_event_id"] in chosen],
    }


def catalogs_to_analyses(
    catalogs: list[dict[str, Any]], selected_global_event_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Validate video-wide IDs once and distribute them to their original windows."""
    index = _catalog_index(catalogs)
    if selected_global_event_ids is None:
        return [catalog_to_analysis(catalog) for catalog in catalogs]
    selected = set(_selected_ids(selected_global_event_ids, set(index), "selected_event_ids"))
    return [catalog_to_analysis(catalog, [event["global_event_id"] for event in catalog["events"]
                                        if event["global_event_id"] in selected]) for catalog in catalogs]


def global_selection_schema(catalogs: list[dict[str, Any]]) -> dict[str, Any]:
    ids = list(_catalog_index(catalogs))
    items: dict[str, Any] = {"type": "string"}
    if ids:
        items["enum"] = ids
    selection: dict[str, Any] = {"type": "array", "items": items}
    if not ids:
        selection["maxItems"] = 0
    return {"type": "json_schema", "json_schema": {"name": "video_event_selection", "schema": {
        "type": "object", "properties": {"selected_event_ids": selection},
        "required": ["selected_event_ids"], "additionalProperties": False,
    }}}


def parse_global_selection(text: str, catalogs: list[dict[str, Any]]) -> list[str]:
    payload = _json_object(text)
    _exact_fields(payload, ("selected_event_ids",), "global_selection")
    return _selected_ids(payload["selected_event_ids"], set(_catalog_index(catalogs)), "selected_event_ids")


def build_global_prompts(
    catalogs: list[dict[str, Any]], prompt_config: dict[str, Any],
) -> tuple[str, str]:
    """Expose only the frozen event facts, never images or editable candidates."""
    _catalog_index(catalogs)
    windows = []
    for catalog in catalogs:
        events = []
        for event in catalog["events"]:
            candidate = event["candidate"]
            events.append({
                **{field: event[field] for field in _EVENT_FIELDS},
                "global_event_id": event["global_event_id"],
                **{field: candidate[field] for field in ("start_sec", "end_sec", "start_frame", "last_frame")},
                **{field: event[field] for field in ("peak_frame", "peak_pts_sec", "peak_sample_id")},
            })
        windows.append({**{field: catalog[field] for field in
                           ("segment_id", "segment_start_sec", "segment_end_sec")}, "events": events})
    values = {
        "video_id": catalogs[0]["video_id"] if catalogs else "",
        "event_table": json.dumps(windows, ensure_ascii=False, separators=(",", ":")),
    }
    system = _prompt_value(prompt_config, "global_system_prompt").strip()
    try:
        user = _prompt_value(prompt_config, "global_user_template").format_map(values).strip()
    except (KeyError, ValueError) as error:
        raise ArtifactValidationError(f"全局事件提示模板格式错误: {error}") from error
    return system, user
