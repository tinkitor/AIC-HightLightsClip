"""Frame identity, decoder reuse and SAM2 input parity without model inference."""
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from video_highlight.common.exceptions import ArtifactValidationError
from video_highlight.common.frame_timeline import FrameTimeline
from video_highlight.stage4_subject_crop.pipeline import process_video
from video_highlight.stage4_subject_crop.propagation_visualizer import PropagationVisualizer
from video_highlight.stage4_subject_crop.grounding_selector import GroundedDetection
from video_highlight.stage4_subject_crop.sam2_adapter import SAM2SubjectTracker
from video_highlight.stage4_subject_crop.subject_tracker import CenterSubjectTracker, TrackPoint
from video_highlight.stage4_subject_crop.video_frames import SAM2SceneImages, SceneFrames, SharedVideoDecoder


class Capture:
    def __init__(self, frames):
        self.frames = frames
        self.cursor = 0
        self.released = False

    def isOpened(self):
        return True

    def grab(self):
        if self.cursor >= len(self.frames):
            return False
        self.cursor += 1
        return True

    def read(self):
        if not self.grab():
            return False, None
        return True, self.frames[self.cursor - 1].copy()

    def get(self, key):
        return 25.0

    def release(self):
        self.released = True


class ArrayTensor:
    """Small CPU tensor shim; real PyTorch is also exercised when installed."""
    def __init__(self, array):
        self.array = np.asarray(array)

    def __getitem__(self, key):
        return ArrayTensor(self.array[key])

    def permute(self, *axes):
        return ArrayTensor(self.array.transpose(axes))

    def to(self, device=None, *, dtype=None):
        return ArrayTensor(self.array.astype(dtype, copy=False)) if dtype else self

    def contiguous(self):
        return ArrayTensor(np.ascontiguousarray(self.array))

    def __isub__(self, other):
        self.array -= other.array
        return self

    def __itruediv__(self, other):
        self.array /= other.array
        return self


class ArrayTorch:
    float32 = np.float32

    @staticmethod
    def tensor(data, dtype):
        return ArrayTensor(np.array(data, dtype=dtype))

    @staticmethod
    def from_numpy(data):
        return ArrayTensor(data)


class VideoFramesTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(123)
        self.frames = [rng.integers(0, 256, (48, 64, 3), dtype=np.uint8) for _ in range(30)]
        self.captures = []

    def capture(self, path):
        cap = Capture(self.frames)
        self.captures.append(cap)
        return cap

    def test_disjoint_spans_share_capture_and_keep_absolute_frames(self):
        with patch('video_highlight.stage4_subject_crop.video_frames.cv2.VideoCapture', self.capture):
            decoder = SharedVideoDecoder(Path('source.mp4'))
            a = decoder.read_scene(4, 7)
            b = decoder.read_scene(18, 23)
            self.assertEqual(decoder.fps, 25)
            self.assertEqual(len(self.captures), 1)
            self.assertEqual(decoder.stats['grabbed_frames'] + decoder.stats['read_frames'], 23)
            for scene, indices in [(a, range(4, 7)), (b, range(18, 23))]:
                for local, absolute in enumerate(indices):
                    ok, encoded = cv2.imencode('.jpg', self.frames[absolute])
                    self.assertTrue(ok)
                    self.assertEqual(scene.payloads[local], encoded.tobytes())
            decoder.close()
            self.assertTrue(self.captures[0].released)

    def test_out_of_order_request_reopens_instead_of_approximate_seek(self):
        with patch('video_highlight.stage4_subject_crop.video_frames.cv2.VideoCapture', self.capture):
            decoder = SharedVideoDecoder(Path('source.mp4'))
            decoder.read_scene(18, 23)
            scene = decoder.read_scene(3, 5)
            self.assertEqual(len(self.captures), 2)
            self.assertTrue(self.captures[0].released)
            self.assertEqual(scene.payloads[0], cv2.imencode('.jpg', self.frames[3])[1].tobytes())
            decoder.close()

    def test_truncated_decode_releases_capture_and_next_interval_can_retry(self):
        with patch('video_highlight.stage4_subject_crop.video_frames.cv2.VideoCapture', self.capture):
            decoder = SharedVideoDecoder(Path('source.mp4'))
            with self.assertRaises(ArtifactValidationError):
                decoder.read_scene(28, 33)
            self.assertTrue(self.captures[0].released)
            self.assertIsNone(decoder.capture)
            self.assertEqual(len(decoder.read_scene(2, 4)), 2)
            decoder.close()

    def test_jpeg_bytes_and_bgr_pixels_match_old_disk_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / '000000.jpg'
            cv2.imwrite(str(path), self.frames[5])
            encoded = cv2.imencode('.jpg', self.frames[5])[1].tobytes()
            self.assertEqual(path.read_bytes(), encoded)
            scene = SceneFrames([encoded])
            np.testing.assert_array_equal(scene.read_bgr(0), cv2.imread(str(path)))

    def test_tensor_inputs_match_official_sync_loader_and_cache_is_bounded(self):
        payloads = [cv2.imencode('.jpg', f)[1].tobytes() for f in self.frames[:5]]
        scene = SceneFrames(payloads)
        images = SAM2SceneImages(scene, ArrayTorch, 32, 'cpu', True)
        for index, payload in enumerate(payloads):
            with Image.open(BytesIO(payload)) as im:
                old = np.array(im.convert('RGB').resize((32, 32))) / 255.0
            old = old.transpose(2, 0, 1).astype(np.float32)
            old -= np.array((.485, .456, .406), dtype=np.float32)[:, None, None]
            old /= np.array((.229, .224, .225), dtype=np.float32)[:, None, None]
            np.testing.assert_array_equal(images[index].array, old)
            self.assertLessEqual(len(images._cache), 2)
        self.assertIs(images[-1], images[4])
        with self.assertRaises(IndexError):
            images[5]
        with tempfile.TemporaryDirectory() as tmp:
            scene.write_bootstrap(Path(tmp))
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ['000000.jpg'])
            self.assertEqual((Path(tmp)/'000000.jpg').read_bytes(), payloads[0])

    def test_real_torch_normalization_matches_official_float32_buffer(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch is optional in the local CPU test environment')
        payload = cv2.imencode('.jpg', self.frames[0])[1].tobytes()
        with Image.open(BytesIO(payload)) as im:
            pixels = np.array(im.convert('RGB').resize((32, 32))) / 255.0
        old = torch.zeros(1, 3, 32, 32, dtype=torch.float32)
        old[0] = torch.from_numpy(pixels).permute(2, 0, 1)
        old -= torch.tensor((.485, .456, .406))[:, None, None]
        old /= torch.tensor((.229, .224, .225))[:, None, None]
        images = SAM2SceneImages(SceneFrames([payload]), torch, 32, 'cpu', True)
        torch.testing.assert_close(images[0], old[0], rtol=0, atol=0)
        async_old = torch.from_numpy(pixels).permute(2, 0, 1)
        async_old -= torch.tensor((.485, .456, .406))[:, None, None]
        async_old /= torch.tensor((.229, .224, .225))[:, None, None]
        async_images = SAM2SceneImages(SceneFrames([payload]), torch, 32, 'cpu', True, True)
        torch.testing.assert_close(async_images[0], async_old, rtol=0, atol=0)

    def test_tracker_session_spans_intervals_and_closes_after_exception(self):
        tracker = object.__new__(SAM2SubjectTracker)
        tracker.config = {}
        observed = []
        def track_scene(video_path, interval, size, start, end, *args):
            frames = tracker._video_decoder.read_scene(start, end)
            observed.append(frames.payloads[0])
            return [TrackPoint(i, [0, 0, 32, 24], 1, 'test') for i in range(start, end)]
        with tempfile.TemporaryDirectory() as tmp, patch('video_highlight.stage4_subject_crop.video_frames.cv2.VideoCapture', self.capture):
            path = Path(tmp)/'source.mp4'
            path.touch()
            tracker._track_scene = track_scene
            with self.assertRaisesRegex(RuntimeError, 'stop'):
                with tracker.video_session(path):
                    for start, end in [(3, 5), (18, 21)]:
                        interval = {'start_frame':start,'end_frame':end,'subject_observations':[]}
                        pts = tracker.track(path, interval, (64, 48), [])
                        self.assertEqual([p.frame for p in pts], list(range(start, end)))
                    raise RuntimeError('stop')
            self.assertEqual(len(self.captures), 1)
            self.assertTrue(self.captures[0].released)
            self.assertIsNone(tracker._video_decoder)
            self.assertEqual(tracker.last_decode_stats['read_frames'], 5)

    def test_disabled_visualizer_does_not_read_lazy_frame(self):
        visualizer = PropagationVisualizer({'enabled':False}, None, 25, 0)
        def should_not_run():
            raise AssertionError('disabled visualization decoded a frame')
        visualizer.save(0, should_not_run, TrackPoint(0, [0,0,32,24], 1, 'test'))

    def test_visualizer_memory_source_matches_file_source(self):
        scene = SceneFrames([cv2.imencode('.jpg', self.frames[0])[1].tobytes()])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'source.jpg'
            source.write_bytes(scene.payloads[0])
            config = {'enabled':True,'save_images':True,'write_video':False}
            point = TrackPoint(0,[8,8,48,36],1,'sam2_anchor')
            for name, frame_source in [('file',source),('memory',lambda:scene.read_bgr(0))]:
                visualizer = PropagationVisualizer(config,root/name,25,0)
                visualizer.save(0,frame_source,point,is_anchor=True)
                visualizer.close()
            self.assertEqual((root/'file/frame_000000.jpg').read_bytes(),
                             (root/'memory/frame_000000.jpg').read_bytes())

    def test_scene_uses_full_memory_sequence_after_one_frame_bootstrap(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch is optional in the local CPU test environment')
        seen = []
        class Predictor:
            image_size = 32
            def init_state(inner, video_path, **kwargs):
                files = list(Path(video_path).glob('*.jpg'))
                self.assertEqual(len(files), 1)
                return {'images':None, 'num_frames':1}
            def masks(inner):
                logits = torch.full((1, 1, 48, 64), -10.)
                logits[:, :, 8:36, 8:48] = 10.
                return [1], logits
            def add_new_points_or_box(inner, inference_state, frame_idx, **kwargs):
                self.assertEqual(inference_state['num_frames'], 5)
                self.assertEqual(len(inference_state['images']), 5)
                return frame_idx, *inner.masks()
            def propagate_in_video(inner, state, start_frame_idx, max_frame_num_to_track, **kwargs):
                for index in range(start_frame_idx, start_frame_idx + max_frame_num_to_track + 1):
                    seen.append(index)
                    self.assertEqual(tuple(state['images'][index].shape), (3, 32, 32))
                    yield index, *inner.masks()
            def reset_state(inner, state):
                state.clear()
        tracker = object.__new__(SAM2SubjectTracker)
        tracker.config = {}
        tracker.visualization_config = {'enabled':False}
        tracker.grounding_config = {}
        tracker.semantic_focus_config = {}
        tracker.use_qwen_spatial_points = True
        tracker.device = 'cpu'
        tracker.amp_dtype = 'none'
        tracker.torch = torch
        tracker.predictor = Predictor()
        detection = GroundedDetection((8, 8, 48, 36), .9, 'person')
        tracker._resolve_detections = lambda *a: ([detection], [detection], [], 'grounding_dino', None)
        tracker._resolve_semantic_focus = lambda *a: ({}, [], None)
        interval = {'video_id':'x','interval_id':'x_0','start_frame':3,'end_frame':8,
                    'subject_observations':[{'frame':3,'grounding_phrases':['person']},
                                            {'frame':6,'grounding_phrases':['person']}]}
        with tempfile.TemporaryDirectory() as tmp, patch('video_highlight.stage4_subject_crop.video_frames.cv2.VideoCapture', self.capture):
            path = Path(tmp)/'source.mp4'
            path.touch()
            points = tracker.track(path, interval, (64, 48), [])
        self.assertEqual([p.frame for p in points], [3,4,5,6,7])
        self.assertTrue(all(p.source.startswith('sam2_grounding_dino') for p in points))
        self.assertEqual(seen, [0,1,2,3,4])
        self.assertEqual(tracker.last_decode_stats['bootstrap_jpeg_files_written'], 1)
        self.assertEqual(tracker.last_decode_stats['read_frames'], 5)

    def test_pipeline_opens_one_session_for_multiple_intervals(self):
        class Tracker(CenterSubjectTracker):
            active = False
            session_count = 0
            calls = 0
            @contextmanager
            def video_session(inner, path):
                inner.session_count += 1
                inner.active = True
                try:
                    yield
                finally:
                    inner.active = False
                    inner.last_decode_stats = {'capture_open_count':1}
            def track(inner, *args):
                self.assertTrue(inner.active)
                inner.calls += 1
                return super().track(*args)
        config = {
            'tracking':{'backend':'center'}, 'runtime':{'interval_error_policy':'error'},
            'crop_candidates':{'fixed_maximum':True}, 'composition':{},
            'optimizer':{}, 'smoothing':{}, 'visualization':{'enabled':False},
        }
        timeline = FrameTimeline(np.arange(31)/25)
        metadata = {'video_id':'x','source_path':'unused.mp4','width':64,'height':48,
                    'frame_count':30,'fps':25.,'targetRatioWH':[16,9],'_frame_timeline':timeline}
        intervals = [{'video_id':'x','interval_id':f'x_{a}','start_frame':a,'end_frame':b,
                      '_frame_timeline':timeline} for a,b in [(2,4),(18,21)]]
        tracker = Tracker(config['tracking'])
        with tempfile.TemporaryDirectory() as tmp, patch(
            'video_highlight.stage4_subject_crop.pipeline.load_video_inputs',
            return_value=(metadata,[],intervals),
        ):
            result = process_video(Path(tmp),Path(tmp),'x',Path(tmp),tracker,config,{},False,False)
        self.assertFalse(tracker.active)
        self.assertEqual(tracker.session_count,1)
        self.assertEqual(tracker.calls,2)
        self.assertEqual(result['prediction_frame_count'],5)
        self.assertEqual(result['decode_stats'],{'capture_open_count':1})


if __name__ == '__main__':
    unittest.main()
