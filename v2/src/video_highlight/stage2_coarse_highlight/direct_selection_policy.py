"""所有视频都有高光：仅选择区间，不再判断有无或选择模式。"""
import json
from . import direct_seconds
from .prompt_builder import build_prompts as render_prompts
from .response_parser import ResponseParseError, _balanced_json_object
from .score_fusion import build_candidate as score_candidate
from .candidate_merger import merge_candidates as merge_intervals

POLICY_VERSION = "all_highlights.v1"
SYSTEM_PROMPT = """你是视频高光片段选择器。每个完整视频都包含需要保留的高光内容。你的任务是找出所有值得保留的高光片段，并给出各片段的时间区间。
高光可以是精彩动作、互动、情绪表达、信息变化，也可以是清楚展示主体、场景或主要内容的有价值片段，不要求一定出现剧烈变化。
逐段判断内容的保留价值。多个片段各自具有价值时都应返回，不必从中选出唯一最佳片段。
同一个事件应保留表达其内容所需的完整过程，不要只截取动作结果的一瞬间，也不要为了连贯而包含长时间等待或无关内容。
对实质重复、没有新增信息的内容，保留表达更清楚、过程更完整的部分。不能仅因为主体相同、动作相似，就认为内容重复；也不能仅因为画面清晰，就把整段视频全部保留。
排除没有保留价值的黑屏、片尾广告、无关镜头及冗长重复内容。运动造成的短暂模糊不应自动导致有价值的动作过程被删除。
只输出规定的JSON。has_highlight固定为true，不输出“没有高光”的判断或说明。每个候选只说明保留内容及其理由。"""

def build_prompts(segment, context, prompt_config, visual_fps):
    prompts = direct_seconds.seconds_prompt_config(prompt_config)
    prompts['system_prompt'] = SYSTEM_PROMPT
    replacements = (
        ('请综合视觉内容、事件完整性和音频变化进行召回判断，选出可能的多个高光片段，粗略的高光片段中应该尽量减少明显的无价值镜头。',
         '请找出当前窗口内所有需要保留的高光片段。'),
        ('如果没有明显高光，则将给定视频片段中的最需要保留的画面作为高光返回。',
         '当前输入只是完整视频的一个窗口；如果本窗口仅有应排除的内容，candidates可为空，has_highlight仍固定为true。不要为填充列表保留广告、黑屏或无关内容。'),
    )
    for old, new in replacements:
        if prompts['user_template'].count(old) != 1:
            raise ValueError('Unexpected baseline selection instruction')
        prompts['user_template'] = prompts['user_template'].replace(old, new)
    prompts['user_template'] += '\n返回前检查：是否遗漏独立的有价值片段，是否截断事件的必要过程，是否包含冗长等待或实质重复内容。summary概括片段内容，reason简短说明保留理由。输出紧凑JSON，不使用制表符。'
    return render_prompts(segment, context, prompts, visual_fps)

def output_schema_for_segment(segment):
    result = direct_seconds.output_schema_for_segment(segment)
    schema = result['json_schema']['schema']
    root = schema['properties']
    root['has_highlight'] = {'type': 'boolean', 'const': True,
        'description': '固定为true；兼容字段，不作是否存在高光的判断'}
    root.pop('no_highlight_reason', None)
    schema['required'] = ['has_highlight', 'candidates']
    root['candidates']['description'] = '当前窗口中所有应保留的高光片段；可多个；仅窗口没有可保留内容时可为空'
    item = root['candidates']['items']
    item['properties'].pop('selection_mode', None)
    item['required'] = [k for k in item['required'] if k != 'selection_mode']
    item['properties']['highlight_score']['description'] = '该片段的保留价值；不要求出现剧烈变化'
    item['properties']['completeness_score']['description'] = '所选内容是否表达完整；不评价精彩程度'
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
