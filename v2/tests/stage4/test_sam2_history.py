"""History bounds, surviving conditioning seeds, and propagation lifecycle."""
import copy
from pathlib import Path
import sys
import unittest
import weakref

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from video_highlight.stage4_subject_crop.sam2_history import SAM2HistoryLimiter, validate_history_limit


def state_for(outputs, total=600):
    return {'num_frames':total, 'obj_ids':[17], 'obj_idx_to_id':{0:17},
            'output_dict_per_obj':{0:outputs},
            'temp_output_dict_per_obj':{0:{'cond_frame_outputs':{},'non_cond_frame_outputs':{}}},
            'point_inputs_per_obj':{0:{}}, 'mask_inputs_per_obj':{0:{}},
            'frames_tracked_per_obj':{0:{}}, 'cached_features':{}}


class HistoryTests(unittest.TestCase):
    def test_240_is_inclusive_and_prunes_all_frame_stores(self):
        state=state_for({'cond_frame_outputs':{0:'old',15:'recent'},
                         'non_cond_frame_outputs':{i:i for i in range(1,241)}})
        for name in ('point_inputs_per_obj','mask_inputs_per_obj','frames_tracked_per_obj'):
            state[name][0]={0:'old',240:'current'}
        state['cached_features']={0:'old',240:'current'}
        state['temp_output_dict_per_obj'][0]['non_cond_frame_outputs']={0:'old',240:'new'}
        limiter=SAM2HistoryLimiter(240)
        limiter.prune(state,240)
        out=state['output_dict_per_obj'][0]
        self.assertEqual(set(out['cond_frame_outputs']),{15})
        self.assertEqual(set(out['non_cond_frame_outputs']),set(range(1,241)))
        for name in ('point_inputs_per_obj','mask_inputs_per_obj','frames_tracked_per_obj'):
            self.assertEqual(state[name][0],{240:'current'})
        self.assertEqual(state['cached_features'],{240:'current'})
        self.assertEqual(limiter.stats['max_retained_frame_count'],240)
        self.assertEqual(limiter.stats['max_retained_frame_span'],240)
        self.assertEqual(state['obj_ids'],[17])

    def test_latest_surviving_prediction_bridges_expired_condition(self):
        prediction=object()
        state=state_for({'cond_frame_outputs':{0:object()},
                         'non_cond_frame_outputs':{238:object(),239:prediction}})
        limiter=SAM2HistoryLimiter(240)
        limiter.prune(state,240)
        out=state['output_dict_per_obj'][0]
        self.assertEqual(set(out['cond_frame_outputs']),{239})
        self.assertIs(out['cond_frame_outputs'][239],prediction)
        self.assertNotIn(239,out['non_cond_frame_outputs'])
        self.assertEqual(limiter.stats['reseeded_objects'],1)

    def test_pending_prediction_is_promoted_in_temp_storage_for_memory_encoding(self):
        state=state_for({'cond_frame_outputs':{0:'old'},'non_cond_frame_outputs':{}})
        temp=state['temp_output_dict_per_obj'][0]
        temp['non_cond_frame_outputs'][250]={'maskmem_features':None}
        SAM2HistoryLimiter(240).prune(state,250)
        self.assertIn(250,temp['cond_frame_outputs'])
        self.assertFalse(temp['non_cond_frame_outputs'])

    def test_fully_expired_object_is_retired_between_generators_only(self):
        state=state_for({'cond_frame_outputs':{0:'old'},'non_cond_frame_outputs':{}})
        retired=[]
        limiter=SAM2HistoryLimiter(240)
        limiter.prune(state,300,retire_object=retired.append)
        self.assertEqual(retired,[17])
        self.assertEqual(limiter.stats['retired_objects'],1)

    def test_expired_output_releases_its_last_reference(self):
        class Payload: pass
        payload=Payload();ref=weakref.ref(payload)
        state=state_for({'cond_frame_outputs':{0:payload,15:'seed'},'non_cond_frame_outputs':{}})
        del payload
        SAM2HistoryLimiter(240).prune(state,240)
        self.assertIsNone(ref())

    def test_600_frames_resume_without_losing_ids_or_final_outputs(self):
        state=state_for({'cond_frame_outputs':{0:'seed'},'non_cond_frame_outputs':{}})
        limiter=SAM2HistoryLimiter(240)
        test=self
        class Predictor:
            closed=0
            def propagate_in_video(self,state,start_frame_idx,max_frame_num_to_track,**kwargs):
                try:
                    test.assertTrue(state['output_dict_per_obj'][0]['cond_frame_outputs'])
                    for frame in range(start_frame_idx,start_frame_idx+max_frame_num_to_track+1):
                        output=state['output_dict_per_obj'][0]
                        keys=set(output['cond_frame_outputs'])|set(output['non_cond_frame_outputs'])
                        test.assertTrue(all(k>=max(0,frame-239) for k in keys))
                        test.assertTrue(output['cond_frame_outputs'])
                        output['non_cond_frame_outputs'][frame]=frame
                        state['frames_tracked_per_obj'][0][frame]={'reverse':False}
                        yield frame,state['obj_ids'],frame
                finally:self.closed+=1
        predictor=Predictor();final=[]
        for start in (0,300):
            for frame,ids,result in limiter.propagate(predictor,state,start_frame_idx=start,max_frame_num_to_track=299):
                self.assertEqual(ids,[17]);final.append(frame)
        self.assertEqual(final,list(range(600)))
        self.assertEqual(predictor.closed,2)
        self.assertLessEqual(limiter.stats['max_retained_frame_count'],240)
        self.assertLessEqual(limiter.stats['max_retained_frame_span'],240)
        self.assertEqual(min(state['frames_tracked_per_obj'][0]),360)

    def test_disabling_preserves_the_original_state(self):
        state=state_for({'cond_frame_outputs':{0:'seed'},'non_cond_frame_outputs':{239:'recent'}})
        before=copy.deepcopy(state)
        SAM2HistoryLimiter(0).prune(state,1000)
        self.assertEqual(state,before)

    def test_invalid_config_is_rejected(self):
        for value in (-1,1,True,2.5,'240',None):
            with self.subTest(value=value),self.assertRaises(ValueError):validate_history_limit(value)
        self.assertEqual(validate_history_limit(240),240)
        self.assertEqual(validate_history_limit(0),0)


if __name__=='__main__':unittest.main()
