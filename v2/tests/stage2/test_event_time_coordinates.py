"""CPU tests: window offsets, irregular PTS, strict validation and legacy parity."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from video_highlight.common.frame_timeline import FrameTimeline
from video_highlight.stage2_coarse_highlight.segment_loader import LoadedSegment
from video_highlight.stage2_coarse_highlight.event_catalog import parse_event_catalog, event_catalog_schema_for_segment
from video_highlight.stage2_coarse_highlight.event_time_coordinates import coordinate_schema, offsets_to_indices, parse_coordinate_catalog
from video_highlight.stage2_coarse_highlight.response_parser import ResponseParseError

def segment():
    timeline=FrameTimeline(np.array([0.,10.,10.1,10.3,10.5,10.8,11.,11.3,11.5,12.]))
    samples=[{'sample_id':90+i,'original_frame':frame,'timestamp_sec':timeline.frame_time(frame),'scene_id':0}
             for i,frame in enumerate((2,4,6,8))]
    return LoadedSegment('test',3,10.,12.,[0],samples,[Path('unused.jpg')]*4,[],[],[],{'_frame_timeline':timeline})

def event():
    return {'event_id':'E0','summary':'moves down','subject':'animal','category':'action_peak',
        'reason':'lands','highlight_score':.9,'completeness_score':1.,'observed_result':'on ground','uncertainty':None,
        'start_offset_sec':.3,'peak_offset_sec':.7,'end_offset_sec':1.2}

class TimeCoordinatesTests(unittest.TestCase):
    def test_mock_backend_accepts_both_coordinate_schemas(self):
        from video_highlight.stage2_coarse_highlight.qwen_adapter import MockQwenBackend
        for mode in ('sample_index', 'offset_seconds'):
            with self.subTest(mode=mode):
                s=segment()
                response=MockQwenBackend().analyze('', '', None, coordinate_schema(s,mode))
                catalog=parse_coordinate_catalog(response.text,s,{},mode)
                self.assertEqual(catalog['local_recommendations'],['e1'])
                e=catalog['events'][0]
                self.assertLessEqual(e['start_index'],e['peak_index'])
                self.assertLessEqual(e['peak_index'],e['end_index'])

    def test_nonzero_window_irregular_pts_and_raw_values_retained(self):
        s=segment(); raw=event()
        cat=parse_coordinate_catalog(json.dumps({'events':[raw],'local_recommendations':['E0']}),s,{},'offset_seconds')
        e=cat['events'][0]
        self.assertEqual((e['start_index'],e['peak_index'],e['end_index']),(0,1,3))
        self.assertEqual(e['candidate']['start_sec'],10.1)
        self.assertEqual(e['candidate']['end_sec'],12.)
        self.assertEqual(e['peak_pts_sec'],10.5)
        self.assertEqual(e['model_offsets_sec']['start_offset_sec'],.3)
        self.assertEqual(raw,event())

    def test_exact_pts_are_not_expanded_and_window_edges_are_bounded(self):
        s=segment()
        self.assertEqual(offsets_to_indices(dict(start_offset_sec=.5,end_offset_sec=1.,peak_offset_sec=.5),s),
                         dict(start_index=1,end_index=2,peak_index=1))
        self.assertEqual(offsets_to_indices(dict(start_offset_sec=0.,end_offset_sec=2.,peak_offset_sec=2.),s),
                         dict(start_index=0,end_index=3,peak_index=3))

    def test_one_frame_and_zero_width_event(self):
        s=segment();s=replace(s,samples=s.samples[:1],frame_paths=s.frame_paths[:1])
        self.assertEqual(offsets_to_indices(dict(start_offset_sec=.3,end_offset_sec=.3,peak_offset_sec=.3),s),
                         dict(start_index=0,end_index=0,peak_index=0))

    def test_rejects_bad_numbers_order_and_wrong_coordinate_fields(self):
        for field,val in [('start_offset_sec',-1),('end_offset_sec',2.1),('peak_offset_sec',True),
                          ('peak_offset_sec',float('nan')),('peak_offset_sec',float('inf')),
                          ('peak_offset_sec',1.8),('end_offset_sec',.1),('start_offset_sec','0.3')]:
            with self.subTest(field=field,val=val):
                e=event();e[field]=val
                with self.assertRaises(ResponseParseError):
                    parse_coordinate_catalog(json.dumps({'events':[e],'local_recommendations':[]}),segment(),{},'offset_seconds')
        e=event();e['start_index']=1
        with self.assertRaises(ResponseParseError):
            parse_coordinate_catalog(json.dumps({'events':[e],'local_recommendations':[]}),segment(),{},'offset_seconds')

    def test_legacy_schema_and_parser_unchanged_and_seconds_schema_has_no_indices(self):
        s=segment();e=event()
        for name in ('start','end','peak'):e.pop(name+'_offset_sec')
        e.update(start_index=0,end_index=2,peak_index=1)
        text=json.dumps({'events':[e],'local_recommendations':['E0']})
        self.assertEqual(parse_coordinate_catalog(text,s,{}),parse_event_catalog(text,s,{}))
        self.assertEqual(coordinate_schema(s),event_catalog_schema_for_segment(s))
        props=coordinate_schema(s,'offset_seconds')['json_schema']['schema']['properties']['events']['items']['properties']
        self.assertFalse(set(props)&{'start_index','end_index','peak_index'})
        self.assertEqual(props['start_offset_sec']['maximum'],2.)

if __name__=='__main__':unittest.main()
