import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from video_highlight.common.frame_timeline import FrameTimeline
from video_highlight.stage2_coarse_highlight import direct_seconds, direct_selection_policy as policy
from video_highlight.stage2_coarse_highlight.response_parser import ResponseParseError

class AllHighlightsTests(unittest.TestCase):
    def setUp(self):
        self.segment = SimpleNamespace(video_id='test', segment_id=0, start_sec=0., end_sec=4., duration_sec=4.,
            samples=[{'timestamp_sec':i/2,'original_frame':i*15,'sample_id':i} for i in range(8)],
            metadata={'_frame_timeline':FrameTimeline(np.arange(121)/30)})
        self.item={'summary':'人物展示','highlight_score':.8,'completeness_score':.9,'category':'other','subject':'person','reason':'完整展示','start_offset_sec':0.,'end_offset_sec':3.5}
        self.scoring={'weights':{'semantic':.6,'event':.4},'min_candidate_score':.44}
    def parse(self,items,**extra):
        return policy.parse_response(json.dumps({'has_highlight':True,'candidates':items,**extra}),self.segment,{})
    def test_multiple_candidates_and_pts_unchanged(self):
        items=[self.item,{**self.item,'start_offset_sec':2.,'end_offset_sec':3.}]
        before=direct_seconds.parse_response(json.dumps({'has_highlight':True,'candidates':items}),self.segment,{})
        result=self.parse(items)
        self.assertEqual(len(result['candidates']),2)
        for a,b in zip(before['candidates'],result['candidates']):
            self.assertEqual(a,{k:v for k,v in b.items() if k!='selection_policy'})
        self.assertTrue(result['has_highlight'])
    def test_false_numeric_missing_flags_rejected(self):
        for value in [False,1,None,'true']:
            with self.subTest(value=value),self.assertRaises(ResponseParseError):self.parse([self.item],has_highlight=value)
        with self.assertRaises(ResponseParseError):policy.parse_response('{"candidates":[]}',self.segment,{})
    def test_old_protocol_fields_rejected(self):
        with self.assertRaises(ResponseParseError):self.parse([self.item],no_highlight_reason=None)
        with self.assertRaises(ResponseParseError):self.parse([{**self.item,'selection_mode':'representative'}])
    def test_empty_window_allowed_but_full_video_not_fabricated(self):
        self.assertEqual(self.parse([])['candidates'],[])
        with self.assertRaisesRegex(ResponseParseError,'Full video'):
            policy.merge_candidates('test',[],4.,{'min_duration_sec':.5})
    def test_original_threshold_not_bypassed(self):
        low=self.parse([{**self.item,'highlight_score':.1,'completeness_score':.1}])['candidates'][0]
        self.assertIsNone(policy.build_candidate(low,self.segment,self.scoring))
        high=self.parse([self.item])['candidates'][0]
        self.assertAlmostEqual(policy.build_candidate(high,self.segment,self.scoring)['coarse_score'],.84)
        self.assertEqual(self.scoring['min_candidate_score'],.44)
    def test_schema_has_constant_flag_and_no_mode_requirements(self):
        s=policy.output_schema_for_segment(self.segment)['json_schema']['schema']
        self.assertIs(s['properties']['has_highlight']['const'],True)
        self.assertNotIn('no_highlight_reason',s['properties'])
        c=s['properties']['candidates']
        self.assertNotIn('maxItems',c)
        self.assertNotIn('selection_mode',c['items']['properties'])
        self.assertNotIn('start_index',c['items']['properties'])
    def test_invalid_seconds_rejected(self):
        for change in [{'start_offset_sec':-1},{'end_offset_sec':5},{'start_offset_sec':3,'end_offset_sec':2}]:
            with self.subTest(change=change),self.assertRaises(ResponseParseError):self.parse([{**self.item,**change}])
    def test_installer_only_changes_selection_hooks(self):
        p=SimpleNamespace(refine_candidates=object())
        original=p.refine_candidates;policy.install(p)
        self.assertIs(p.refine_candidates,original)
        self.assertIs(p.merge_candidates,policy.merge_candidates)

if __name__=='__main__':unittest.main()
