"""所有视频都有高光：仅选择区间，不再判断有无或选择模式。"""
import json
import re
from . import direct_seconds
from .prompt_builder import build_prompts as render_prompts
from .response_parser import ResponseParseError, _balanced_json_object
from .score_fusion import build_candidate as score_candidate
from .candidate_merger import merge_candidates as merge_intervals

POLICY_VERSION = "empty_highlight_review.v1"
SYSTEM_PROMPT = '你负责复核首次未选出任何高光的视频，并选择值得保留的片段。\n\n本次任务不是判断视频有没有惊艳或罕见的场面，而是找出视频中有观看价值、能表达主体内容的部分。日常动作、人物活动、物品展示和环境画面，也可以具有保留价值。\n\n按以下顺序选择：\n\n1. 优先寻找遗漏的明确高光：\n有意义的动作或变化、人物互动、情绪表达、信息展示，以及有特点的视觉内容。找到多个独立且不重复的高光时，应分别保留，不限制为一个。\n\n2. 若没有明确高潮，选择代表性内容：\n找出最能说明“主体是谁、在做什么、展示什么”的连续片段。\n动作普通、变化较少、没有反转，不是排除它的充分理由。\n但仅仅清晰、有主体或发生切镜，也不足以决定保留；必须指出该片段具体表达了什么。\n\n3. 确定时间范围：\n保留足以理解所选内容的最短完整过程。\n去掉无信息的等待、重复和结束后的拖尾。\n同一连续过程不要因动作小变化或切镜而拆成多段。\n不同片段只有提供独立内容时才另选。\n只有整段都对表达内容有用时，才选择整个窗口。\n\n只依据提供的画面和辅助信息判断，不编造动作、情绪或未展示的结果。\n\n评分：\nhighlight_score为0到1，评价该片段的具体观看价值和代表性。\n没有明显高潮不等于0分；也不能仅因画面清晰或为了产生候选而给高分。\ncompleteness_score为0到1，评价所选范围是否足以理解其内容。\n两项分别评分，不相互替代。\nsummary简述实际内容；reason用一句话说明保留价值，避免泛泛的“精彩、完整、清晰”。\n\n已知任务中的完整视频应有可保留内容，应先完成上述两层复核，再决定输出。\n若当前输入覆盖完整视频，优先给出有画面依据的非空候选；\n若仅覆盖部分窗口，不要求每个窗口都有候选。\n无法识别出任何有依据的可保留内容时，允许返回空数组交由人工复核，不虚构区间。\n\n只输出符合给定schema的紧凑JSON，不使用制表符。\nhas_highlight固定为true，不代表每个窗口必须有候选，也不参与评分。'

WINDOW_IDS = {}

def build_prompts(segment, context, prompt_config, visual_fps):
    from . import simplified_selection_policy as original
    _, user = original.build_prompts(segment, context, prompt_config, visual_fps)
    ids = WINDOW_IDS.get(str(segment.video_id), [])
    coverage = '完整视频' if len(ids) == 1 else (f'完整视频的第{ids.index(segment.segment_id)+1}个窗口，共{len(ids)}个窗口' if segment.segment_id in ids else '部分窗口')
    user = user.replace('start_offset_sec <= end_offset_sec', 'start_offset_sec < end_offset_sec')
    user += f"\n\n这是一次整视频首轮候选为空后的复核。\n输入覆盖范围：{coverage}\n请直接依据画面重新选择，不沿用首轮没有高光的结论。\n先找明确高光，再检查是否存在值得保留的代表性内容。\n按时间排序输出候选；不要输出零时长片段。"
    return SYSTEM_PROMPT, user


def output_schema_for_segment(segment):
    result = direct_seconds.output_schema_for_segment(segment)
    schema = result['json_schema']['schema']
    root = schema['properties']
    root['has_highlight'] = {'type': 'boolean', 'const': True,
        'description': '固定为true，不参与候选数量和评分判断'}
    root.pop('no_highlight_reason', None)
    schema['required'] = ['has_highlight', 'candidates']
    root['candidates']['description'] = '复核后选出的明确高光或有具体观看价值的代表性内容，按时间排序；不重复拆分；确无有依据内容时交人工复核'
    item = root['candidates']['items']
    item['properties'].pop('selection_mode', None)
    item['required'] = [k for k in item['required'] if k != 'selection_mode']
    item['properties']['highlight_score']['description'] = '0到1，评价具体观看价值和代表性；普通动作不等于0分，不为产生候选虚抬分数'
    item['properties']['completeness_score']['description'] = '0到1，评价所选范围是否足以理解内容，与观看价值分别评分'
    item['properties']['summary']['description'] = '简述实际发生的内容'
    item['properties']['reason']['description'] = '用一句话指出实际内容的具体保留价值或代表性'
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
