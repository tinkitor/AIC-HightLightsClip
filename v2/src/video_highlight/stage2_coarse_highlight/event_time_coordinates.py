"""Opt-in window-relative seconds for the visual event catalog.

Model offsets are retained for audit. Only this adapter converts them to the
existing inclusive sample-index contract; downstream scoring/refinement stays
unchanged. It never assumes a fixed FPS or temporal patch size.
"""
from bisect import bisect_left, bisect_right
from copy import deepcopy
import json
import math

from .event_catalog import (build_catalog_prompts, event_catalog_schema_for_segment,
                            parse_event_catalog, _json_object, _exact_fields, _EVENT_FIELDS)
from .prompt_builder import build_prompts
from .response_parser import ResponseParseError

COORDINATES = ('sample_index', 'offset_seconds')
TIME_FIELDS = ('start_offset_sec', 'end_offset_sec', 'peak_offset_sec')
INDEX_FIELDS = ('start_index', 'end_index', 'peak_index')


def coordinate_schema(segment, coordinate_system='sample_index'):
    if coordinate_system not in COORDINATES:
        raise ValueError('Unknown event coordinate system')
    schema = event_catalog_schema_for_segment(segment)
    if coordinate_system == 'sample_index':
        return schema
    item = schema['json_schema']['schema']['properties']['events']['items']
    for index, time in zip(INDEX_FIELDS, TIME_FIELDS):
        item['properties'].pop(index)
        item['properties'][time] = {
            'type': 'number', 'minimum': 0, 'maximum': segment.duration_sec,
            'description': '按视频画面的 seconds 标签定位，单位秒，相对当前窗口起点；不是图片编号。'
        }
        item['required'][item['required'].index(index)] = time
    schema['json_schema']['name'] = 'video_event_catalog_seconds'
    return schema


def coordinate_prompts(segment, context, prompts, visual_fps, coordinate_system='sample_index'):
    if coordinate_system == 'sample_index':
        return build_catalog_prompts(segment, context, prompts, visual_fps)
    if coordinate_system != 'offset_seconds':
        raise ValueError('Unknown event coordinate system')
    return build_prompts(segment, context, {
        'system_prompt': prompts['catalog_seconds_system_prompt'],
        'user_template': prompts['catalog_seconds_user_template'],
    }, visual_fps)


def offsets_to_indices(item, segment):
    offsets = []
    for field in TIME_FIELDS:
        value = item[field]
        if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= segment.duration_sec:
            raise ResponseParseError(f'{field} 必须为当前窗口 [0,duration] 内的有限秒数，不能为布尔值')
        offsets.append(float(value))
    start, end, peak = offsets
    if not start <= peak <= end:
        raise ResponseParseError('必须满足 start_offset_sec <= peak_offset_sec <= end_offset_sec')
    pts = [float(s['timestamp_sec']) - segment.start_sec for s in segment.samples]
    if not pts or any(not math.isfinite(t) for t in pts) or any(a >= b for a,b in zip(pts, pts[1:])):
        raise ResponseParseError('输入采样 PTS 必须非空且严格递增')
    # Tolerance only absorbs floating-point roundoff at an exact sample PTS.
    left = max(0, min(len(pts)-1, bisect_right(pts, start + 1e-9)-1))
    right = max(left, min(len(pts)-1, bisect_left(pts, end - 1e-9)))
    peak_index = min(range(left, right+1), key=lambda i: (abs(pts[i]-peak), i))
    return {'start_index':left, 'end_index':right, 'peak_index':peak_index}


def parse_coordinate_catalog(text, segment, parsing_config, coordinate_system='sample_index'):
    if coordinate_system == 'sample_index':
        return parse_event_catalog(text, segment, parsing_config)
    if coordinate_system != 'offset_seconds':
        raise ValueError('Unknown event coordinate system')
    payload = _json_object(text)
    _exact_fields(payload, ('events','local_recommendations'), 'catalog')
    if not isinstance(payload['events'], list):
        raise ResponseParseError('events 必须是数组')
    fields = tuple(dict(zip(INDEX_FIELDS,TIME_FIELDS)).get(f,f) for f in _EVENT_FIELDS)
    mapped = deepcopy(payload)
    originals = []
    for n, (original,item) in enumerate(zip(payload['events'],mapped['events'])):
        _exact_fields(original,fields,f'events[{n}]')
        indices = offsets_to_indices(original,segment)
        originals.append({field:original[field] for field in TIME_FIELDS})
        for field in TIME_FIELDS:
            item.pop(field)
        item.update(indices)
    catalog = parse_event_catalog(json.dumps(mapped,ensure_ascii=False),segment,parsing_config)
    catalog['coordinate_system'] = coordinate_system
    catalog['coordinate_mapping'] = 'sample_pts_floor_start_ceil_end_nearest_peak_v1'
    for event, offsets in zip(catalog['events'], originals):
        event['model_offsets_sec'] = offsets
    return catalog
