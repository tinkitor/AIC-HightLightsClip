"""所有视频都有高光：仅选择区间，不再判断有无或选择模式。"""
import json
import re
from . import direct_seconds
from .prompt_builder import build_prompts as render_prompts
from .response_parser import ResponseParseError, _balanced_json_object
from .score_fusion import build_candidate as score_candidate
from .candidate_merger import merge_candidates as merge_intervals

POLICY_VERSION = "all_highlights.simplified.v2"
SYSTEM_PROMPT = '你负责从视频中选择高光片段。已知每个完整视频至少有一处高光；当前输入可能只是其中一个窗口。\n\n高光是具有具体观看价值的内容：精彩动作、有效互动、鲜明情绪、重要信息，或有突出视觉表现的画面。画面清晰、主体出现或镜头切换，本身不足以构成高光。\n\n先确定值得保留的内容，再确定时间范围：\n1. 找出当前窗口内各处高光，不限制为一处，也不为增加数量而拆段。\n2. 每处保留足以看懂其内容的连续片段，包含必要的起因和结果，去掉无助于理解的等待、铺垫和结束后的拖尾。\n3. 同一连续内容中的动作变化或镜头切换通常合为一段。其他片段只有带来独立的动作、信息、情绪或视觉价值时才另选；实质重复的内容保留表达更清楚的一段。\n\n只依据可见内容判断，不猜测未展示的事件。当前窗口没有符合标准的片段时，candidates可为空。\n\n只输出紧凑JSON，不使用制表符。has_highlight固定为true，它是协议字段，不要求每个窗口都产生候选。'

def build_prompts(segment, context, prompt_config, visual_fps):
    # Model-facing text has one clock; original segment/sample metadata is untouched.
    timeline = '\n'.join(
        f"seconds={float(row['timestamp_sec']) - segment.start_sec:.3f}s, scene_id={int(row['scene_id'])}"
        for row in segment.samples)
    def relative_audio(text):
        return re.sub(r'^\[(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)\)s',
            lambda m: f"[{float(m[1])-segment.start_sec:.3f},{float(m[2])-segment.start_sec:.3f})s",
            text, flags=re.MULTILINE)
    user = f"""当前窗口：video_id={segment.video_id}，segment_id={segment.segment_id}
窗口时长：{segment.duration_sec:.3f}秒；视觉采样率：约{visual_fps:.3f}FPS。
画面seconds标签及下列时间线统一使用相对当前窗口起点的秒数，每个窗口从0重新计时。
抽样帧时间线：
{timeline}
音频事件：
{relative_audio(context['audio_events'])}
音频强度：
{relative_audio(context['audio_timeline'])}
语音内容：
{relative_audio(context['asr_timeline'])}

选择符合系统规则的高光片段，按时间排序。
start_offset_sec和end_offset_sec使用上述窗口相对秒数，end包含该时刻的图。
必须满足0 <= start_offset_sec <= end_offset_sec <= {segment.duration_sec:.3f}。
"""
    return SYSTEM_PROMPT, user.strip()


def output_schema_for_segment(segment):
    result = direct_seconds.output_schema_for_segment(segment)
    schema = result['json_schema']['schema']
    root = schema['properties']
    root['has_highlight'] = {'type': 'boolean', 'const': True,
        'description': '固定为true，不参与候选数量和评分判断'}
    root.pop('no_highlight_reason', None)
    schema['required'] = ['has_highlight', 'candidates']
    root['candidates']['description'] = '当前窗口内符合高光标准的片段，按时间排序；同一连续内容不重复拆分；没有符合标准的片段时可为空'
    item = root['candidates']['items']
    item['properties'].pop('selection_mode', None)
    item['required'] = [k for k in item['required'] if k != 'selection_mode']
    item['properties']['highlight_score']['description'] = '按高光标准评价观看价值；不要把清晰度或过程完整性当作高光价值'
    item['properties']['completeness_score']['description'] = '所选区间是否足以理解该内容'
    item['properties']['summary']['description'] = '简述实际发生的内容'
    item['properties']['reason']['description'] = '指明具体值得保留的动作、信息、情绪或视觉表现'
    for name in ('start_offset_sec', 'end_offset_sec'):
        item['properties'][name]['description'] = '窗口相对秒数，与画面seconds标签及文字时间线一致。'
    result['json_schema']['name'] = 'video_all_highlights_seconds'
    return result

def parse_response(text, segment, config):
    try:
        original = json.loads(_balanced_json_object(text))
    except json.JSONDecodeError as error:
        raise ResponseParseError(str(error)) from error
    if not isinstance(original, dict) or set(original) != {'has_highlight', 'candidates'}:
        raise ResponseParseError('Expected only has_highlight and candidates')
    if original['has_highlight'] is not True:
        raise ResponseParseError('has_highlight must be true')
    if not isinstance(original['candidates'], list):
        raise ResponseParseError('Expected candidates array')
    schema = output_schema_for_segment(segment)['json_schema']['schema']['properties']['candidates']['items']
    for candidate in original['candidates']:
        if not isinstance(candidate, dict) or set(candidate) != set(schema['required']):
            raise ResponseParseError('Missing or unexpected candidate fields; selection_mode is not used')
    result = direct_seconds.parse_response(text, segment, config)
    result['selection_policy'] = POLICY_VERSION
    for candidate in result['candidates']:
        candidate['selection_policy'] = POLICY_VERSION
    return result

def build_candidate(analysis, segment, config):
    # 原评分权重和阈值不变；不再按代表性模式豁免。
    candidate = score_candidate(analysis, segment, config)
    if candidate is not None:
        candidate.update(selection_policy=POLICY_VERSION, score_filter_bypassed=False)
    return candidate

def merge_candidates(video_id, candidates, duration_sec, config):
    result = merge_intervals(video_id, candidates, duration_sec, config)
    if not result:
        raise ResponseParseError('Full video has no retained candidates after scoring/merging; review required, no fabricated fallback')
    return result

def install(pipeline):
    pipeline.build_prompts = build_prompts
    pipeline.output_schema_for_segment = output_schema_for_segment
    pipeline.parse_response = parse_response
    pipeline.build_candidate = build_candidate
    pipeline.merge_candidates = merge_candidates
