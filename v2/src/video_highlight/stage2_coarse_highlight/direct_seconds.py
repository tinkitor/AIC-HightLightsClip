"""Experimental coordinate-only adapter for the unchanged 1016 direct flow."""
from bisect import bisect_left, bisect_right
from copy import deepcopy
import json
import math
from .prompt_builder import build_prompts as _build_prompts, output_schema_for_segment as _schema
from .response_parser import parse_response as _parse_response, _balanced_json_object, ResponseParseError

PROMPT_REPLACEMENTS = (
    ('输入图按顺序编号 index=0,1,2,...，每次请求都从0重新开始。',
     '按视频画面的 seconds 标签定位，返回相对当前窗口起点的秒数，每次请求都从0重新开始。'),
    ('边界只返回这个序号，不返回秒数，不做时间或源视频帧号换算。证据由程序生成，不输出证据数组。',
     '边界只返回窗口内秒数，不返回图片序号或源视频帧号。证据由程序生成，不输出证据数组。'),
    ('start_index 是第一张保留图的序号，end_index 是最后一张保留图的序号（包含该图）。',
     'start_offset_sec 是保留片段开始的窗口内秒数，end_offset_sec 是保留片段结束的窗口内秒数（包含该时刻的图）。'),
    ('必须满足 start_index <= end_index，且序号都在上述输入列表中。',
     '必须满足 0 <= start_offset_sec <= end_offset_sec <= 片段时长。'),
    ('例如保留第1到第14张输入图，应返回 start_index=0、end_index=13。程序负责映射真实 PTS。',
     '例如保留当前窗口内第1秒至第4秒，应返回 start_offset_sec=1.0、end_offset_sec=4.0。程序负责映射真实 PTS。'),
)

def seconds_prompt_config(prompts):
    result = deepcopy(prompts)
    for old, new in PROMPT_REPLACEMENTS:
        if result['user_template'].count(old) != 1:
            raise ValueError('Unexpected baseline prompt; coordinate-only replacement refused')
        result['user_template'] = result['user_template'].replace(old, new)
    assert result['system_prompt'] == prompts['system_prompt']
    return result

def build_prompts(segment, context, prompt_config, visual_fps):
    return _build_prompts(segment, context, seconds_prompt_config(prompt_config), visual_fps)

def output_schema_for_segment(segment):
    result = _schema(segment)
    item = result['json_schema']['schema']['properties']['candidates']['items']
    for old, new in [('start_index', 'start_offset_sec'), ('end_index', 'end_offset_sec')]:
        item['properties'].pop(old)
        item['properties'][new] = {'type': 'number', 'minimum': 0, 'maximum': segment.duration_sec,
                                  'description': '按视频画面的 seconds 标签定位，相对当前窗口起点的秒数，不是图片编号。'}
        item['required'][item['required'].index(old)] = new
    result['json_schema']['name'] = 'video_highlight_analysis_seconds'
    return result

def boundary_indices(start, end, segment):
    for name, value in [('start_offset_sec', start), ('end_offset_sec', end)]:
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= segment.duration_sec:
            raise ResponseParseError(f'{name} must be finite seconds within the window')
    if start > end:
        raise ResponseParseError('Reversed seconds interval')
    pts = [float(s['timestamp_sec']) - segment.start_sec for s in segment.samples]
    if not pts or any(not math.isfinite(t) for t in pts) or any(a >= b for a,b in zip(pts, pts[1:])):
        raise ResponseParseError('Sample PTS must be nonempty and strictly increasing')
    left = max(0, min(len(pts)-1, bisect_right(pts, start+1e-9)-1))
    right = max(left, min(len(pts)-1, bisect_left(pts, end-1e-9)))
    return left, right

def parse_response(text, segment, config):
    try:
        original = json.loads(_balanced_json_object(text))
    except json.JSONDecodeError as error:
        raise ResponseParseError(str(error)) from error
    if not isinstance(original, dict) or not isinstance(original.get('candidates'), list):
        raise ResponseParseError('Expected object with candidates array')
    mapped = deepcopy(original)
    offsets = []
    for item in mapped['candidates']:
        if not isinstance(item, dict) or 'start_index' in item or 'end_index' in item:
            raise ResponseParseError('Expected seconds-only candidate')
        if 'start_offset_sec' not in item or 'end_offset_sec' not in item:
            raise ResponseParseError('Missing seconds boundary')
        start, end = item.pop('start_offset_sec'), item.pop('end_offset_sec')
        left, right = boundary_indices(start, end, segment)
        item.update(start_index=left, end_index=right)
        offsets.append({'start_offset_sec': start, 'end_offset_sec': end})
    result = _parse_response(json.dumps(mapped, ensure_ascii=False), segment, config)
    result.update(coordinate_system='offset_seconds', coordinate_mapping='sample_pts_floor_start_ceil_end_v1')
    for candidate, original_offsets in zip(result['candidates'], offsets):
        candidate['model_offsets_sec'] = original_offsets
    return result
