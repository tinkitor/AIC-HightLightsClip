import copy
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from video_highlight.stage2_coarse_highlight import (
    direct_selection_policy as original,
    simplified_selection_policy as simplified,
    empty_review_policy as review,
)
from video_highlight.stage2_coarse_highlight.response_parser import ResponseParseError


class PromptPolicyTests(unittest.TestCase):
    def setUp(self):
        self.segment = SimpleNamespace(video_id="26", segment_id=1, start_sec=24.,
            end_sec=28., duration_sec=4., samples=[
                {"timestamp_sec":24.5,"scene_id":2,"original_frame":735,"sample_id":0}])
        self.context = {key:"[24.500,25.000)s sample" for key in
            ("audio_events", "audio_timeline", "asr_timeline")}

    def test_relative_clock_does_not_modify_input(self):
        before = copy.deepcopy(self.segment.samples)
        _, text = simplified.build_prompts(self.segment,self.context,{},2.)
        self.assertIn("seconds=0.500s",text)
        self.assertEqual(text.count("[0.500,1.000)s sample"),3)
        self.assertEqual(self.segment.samples,before)

    def test_coverage_is_driven_by_window_manifest(self):
        for ids, expected in [([1],"输入覆盖范围：完整视频\n"),
                              ([0,1],"第2个窗口，共2个窗口"),([],"输入覆盖范围：部分窗口")]:
            with self.subTest(ids=ids), patch.object(review,"WINDOW_IDS",{"26":ids}):
                system,text=review.build_prompts(self.segment,self.context,{},2.)
                self.assertIn(expected,text)
                self.assertIn("start_offset_sec < end_offset_sec",text)
                self.assertIn("highlight_score为0到1",system)

    def test_schema_structure_stays_identical(self):
        def structural(value):
            if isinstance(value,dict):
                return {k:structural(v) for k,v in value.items() if k!="description"}
            if isinstance(value,list): return [structural(v) for v in value]
            return value
        schemas=[structural(p.output_schema_for_segment(self.segment)) for p in
                 (original,simplified,review)]
        self.assertEqual(schemas[0],schemas[1])
        self.assertEqual(schemas[1],schemas[2])

    def test_review_does_not_turn_empty_into_success(self):
        for policy in (simplified,review):
            with self.subTest(policy=policy.POLICY_VERSION):
                self.assertEqual(policy.parse_response('{"has_highlight":true,"candidates":[]}',self.segment,{})['candidates'],[])
                with self.assertRaises(ResponseParseError):
                    policy.merge_candidates("26",[],28.,{"min_duration_sec":.5})

    def test_frozen_generation_and_scoring(self):
        folder=Path(__file__).resolve().parents[2]/"configs/stage2/qwen_simplified_20261021"
        config=json.loads((folder/"config_new.json").read_text())
        self.assertEqual(config['generation']['max_tokens'],4096)
        self.assertEqual(config['generation']['extra_body']['thinking_token_budget'],1024)
        self.assertIs(config['boundary_refinement']['enable_thinking'],False)
        self.assertEqual(config['scoring']['min_candidate_score'],.44)
        self.assertEqual(config['runtime']['video_workers'],1)


if __name__ == "__main__":
    unittest.main()
