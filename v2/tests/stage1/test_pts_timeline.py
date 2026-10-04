"""PTS regressions across the pipeline, using only temporary synthetic media."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from video_highlight.common.exceptions import ArtifactValidationError
from video_highlight.common.frame_timeline import FrameTimeline, attach_frame_timeline, probe_frame_timeline, require_pts_success
from video_highlight.common.timed_video import encode_timed_images
from video_highlight.stage1_preprocess.pipeline import process_video
from video_highlight.stage1_preprocess.scene_detector import detect_scenes
from video_highlight.stage2_coarse_highlight.segment_loader import LoadedVideo, load_segment
from video_highlight.stage2_coarse_highlight.video_payload import _encode_frames, frame_durations, playback_plan
from video_highlight.stage3_boundary_refine.boundary_decoder import BoundaryDecision
from video_highlight.stage3_boundary_refine.candidate_decoder import DecodedCandidate, decode_candidate
from video_highlight.stage3_boundary_refine.frame_mapper import map_passthrough, map_refined
from video_highlight.stage3_5_subject_point.frame_sampler import plan_sample_frames, sample_interval
from video_highlight.stage4_subject_crop.subject_tracker import CenterSubjectTracker
from video_highlight.stage4_subject_crop.trajectory_smoother import smooth_trajectory
from video_highlight.stage4_subject_crop.propagation_visualizer import _encode_images


def irregular() -> FrameTimeline:
    return FrameTimeline(np.array([0.0, 0.04, 0.08, 0.5, 0.9, 1.1, 1.8, 2.0]))


class TimelineRegressionTests(unittest.TestCase):
    def test_half_open_boundaries_and_eof(self):
        timeline = irregular()
        self.assertEqual(timeline.floor_frame(0.49), 2)
        self.assertEqual(timeline.ceil_frame(0.49), 3)
        self.assertEqual(timeline.floor_frame(0.5), 3)
        self.assertEqual(timeline.ceil_frame(0.5), 3)
        self.assertEqual(timeline.ceil_frame(2.0), 7)
        result = map_passthrough({"start_sec": 0.49, "end_sec": 2.0},
                                 {"fps": 3.5, "_frame_timeline": timeline})
        self.assertEqual((result["start_frame"], result["end_frame"]), (2, 7))

    def test_pts_sampling_and_observation_timestamp(self):
        timeline = irregular()
        self.assertEqual(plan_sample_frames(1, 7, 3.5, 2, timeline), [1, 4, 5, 6])
        self.assertEqual(timeline.frame_time(4), 0.9)
        self.assertNotAlmostEqual(timeline.frame_time(4), 4 / 3.5)

    def test_refined_end_uses_next_sample_pts(self):
        timeline = irregular()
        decoded = DecodedCandidate("x", np.array([0.04, 0.9, 1.8]),
                                   np.array([1, 4, 6]), np.zeros((3, 8, 8)), 2)
        mapped = map_refined(decoded, BoundaryDecision(0, 1, 1, 1, "ok"),
                             {"start_sec": 0.04, "end_sec": 2}, {"_frame_timeline": timeline})
        self.assertEqual(mapped["end_frame"], 6)
        self.assertEqual(mapped["end_sec"], 1.8)
        tail = map_refined(decoded, BoundaryDecision(0, 2, 1, 1, "ok"),
                           {"start_sec": 0.04, "end_sec": 2}, {"_frame_timeline": timeline})
        self.assertEqual(tail["end_frame"], 7)

    def test_save_load_and_missing_old_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            metadata = {"frame_count": 7, "duration_sec": 2.0}
            with self.assertRaisesRegex(ArtifactValidationError, "overwrite"):
                attach_frame_timeline(metadata, root)
            irregular().save(root / "frame_timeline.npz")
            timeline = attach_frame_timeline(metadata, root)
            np.testing.assert_array_equal(timeline.boundaries_sec, irregular().boundaries_sec)
            with self.assertRaisesRegex(ArtifactValidationError, "帧数"):
                attach_frame_timeline({"frame_count": 8, "duration_sec": 2.0}, root)
            (root / "_SUCCESS.json").write_text('{"status":"success"}')
            with self.assertRaisesRegex(ArtifactValidationError, "overwrite"):
                require_pts_success(root)

    def test_invalid_pts_are_rejected(self):
        for values in ([0, 0.1, 0.1], [0, float("nan"), 1], [0.1, 0.2], [0, 0.3, 0.2]):
            with self.subTest(values=values), self.assertRaises(ArtifactValidationError):
                FrameTimeline(np.array(values))

    def test_probe_normalizes_nonzero_pts_origin_and_terminal_duration(self):
        frames = [{"best_effort_timestamp_time": str(value), "duration_time": "0.25"}
                  for value in (5.0, 5.1, 5.8)]
        with patch("video_highlight.common.frame_timeline.subprocess.run", return_value=Mock(
            returncode=0, stdout=json.dumps({"frames": frames})
        )):
            timeline = probe_frame_timeline("unused", 99)
        np.testing.assert_allclose(timeline.boundaries_sec, [0, 0.1, 0.8, 1.05])
        self.assertEqual(timeline.origin_sec, 5)

    def test_scene_seconds_come_from_frame_pts(self):
        # PySceneDetect's get_seconds is deliberately unusable here.
        timecodes = [Mock(get_frames=Mock(return_value=index)) for index in (0, 3, 7)]
        manager = Mock()
        manager.get_scene_list.return_value = [(timecodes[0], timecodes[1]), (timecodes[1], timecodes[2])]
        with patch("video_highlight.stage1_preprocess.scene_detector.open_video"), patch(
            "video_highlight.stage1_preprocess.scene_detector.SceneManager", return_value=manager
        ):
            scenes = detect_scenes("x", "unused", {"detect_fades": False}, irregular())
        self.assertEqual(scenes[0]["end_sec"], 0.5)
        self.assertEqual(scenes[1]["end_sec"], 2)

    def test_center_interpolates_in_real_time(self):
        rows = [{"schema_version": "stage3.5.v4", "frame": frame,
                 "recommended_crop_center": center, "recommended_crop_confidence": 1.0}
                for frame, center in [(1, [0.2, 0.5]), (5, [0.8, 0.5])]]
        center, _ = CenterSubjectTracker._recommendation_at(rows, 3, (1000, 500), irregular())
        expected_x = (0.2 + (0.5 - 0.04) / (1.1 - 0.04) * 0.6) * 1000
        self.assertAlmostEqual(center[0], expected_x)
        self.assertNotAlmostEqual(center[0], 500)

    def test_smoothing_cfr_stays_equivalent_and_vfr_scales_by_elapsed_time(self):
        crops = [(100., 100., 100., 100.), (300., 100., 100., 100.), (300., 100., 100., 100.)]
        config = {"max_center_step_ratio": 0, "center_alpha": 0.25}
        baseline = smooth_trajectory(crops, (1000, 500), (1, 1), config)
        cfr = smooth_trajectory(crops, (1000, 500), (1, 1), config, FrameTimeline(np.arange(4) / 30), [0, 1, 2])
        np.testing.assert_allclose(baseline, cfr)
        vfr = smooth_trajectory(crops, (1000, 500), (1, 1), config, FrameTimeline(np.array([0., .01, .11, .12])), [0, 1, 2])
        self.assertLess(vfr[1][0], cfr[1][0])
        self.assertGreater(vfr[2][0], cfr[2][0])


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/FFprobe required")
class SyntheticVideoRegressionTests(unittest.TestCase):
    def images(self, root, count):
        paths = []
        for index in range(count):
            path = root / f"frame_{index:06d}.jpg"
            ok, data = cv2.imencode(".jpg", np.full((64, 64, 3), index * 30 % 240, np.uint8))
            self.assertTrue(ok)
            path.write_bytes(data.tobytes())
            paths.append(path)
        return paths

    def test_capped_long_window_preserves_actual_clock(self):
        with tempfile.TemporaryDirectory(prefix="pts-长窗口-") as temp:
            root = Path(temp)
            paths = self.images(root, 80)
            samples = [{"sample_id": i, "timestamp_sec": 10.13 + i * .5, "original_frame": i,
                        "scene_id": 0, "image_path": path.name} for i, path in enumerate(paths)]
            video = LoadedVideo("x", root, {}, [], [], {i: row for i, row in enumerate(samples)}, [], [], [])
            row = {"segment_id": 0, "start_sec": 10., "end_sec": 50., "sample_ids": list(range(80))}
            segment = load_segment(video, row, 64)
            self.assertEqual(len(segment.samples), 64)
            self.assertAlmostEqual(sum(frame_durations(segment)), 40)
            with self.assertRaisesRegex(ArtifactValidationError, "jpeg_sequence"):
                _encode_frames(segment, {"fps": 2}, root)
            out = _encode_frames(segment, {"fps": 4}, root)
            data = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
                              "format=duration:frame=best_effort_timestamp_time", "-of", "json", str(out)]))
            self.assertAlmostEqual(float(data["format"]["duration"]), 40, places=3)
            timestamps = [float(frame["best_effort_timestamp_time"]) for frame in data["frames"]]
            indices, fps = playback_plan(segment, 4)
            self.assertEqual(len(indices), 160)
            self.assertEqual(fps, 4)
            self.assertEqual(len(set(indices)), 64)
            self.assertEqual(indices[:2], [0, 0])
            expected = np.arange(160) / 4
            np.testing.assert_allclose(timestamps, expected, atol=1e-5)

    def test_fractional_window_has_consistent_cfr_duration_and_decoder_fps(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = self.images(root, 7)
            samples = [{"sample_id": i, "timestamp_sec": i * 4.0} for i in range(7)]
            from video_highlight.stage2_coarse_highlight.segment_loader import LoadedSegment
            segment = LoadedSegment("x", 0, 0., 25.967, [], samples, paths, [], [], [], {})
            out = _encode_frames(segment, {"fps": 2}, root)
            capture = cv2.VideoCapture(str(out))
            self.assertTrue(capture.isOpened())
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = capture.get(cv2.CAP_PROP_FPS)
            capture.release()
            self.assertEqual(count, 52)
            self.assertAlmostEqual(count / fps, 25.967, places=5)

    def test_real_vfr_decoding_and_stage1_persistence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = self.images(root, 7)
            source = root / "x.mp4"
            encode_timed_images(paths, np.diff(irregular().boundaries_sec).tolist(), source)
            timeline = probe_frame_timeline(source, 2.000001)
            metadata = {"source_path": str(source), "frame_count": timeline.frame_count,
                        "duration_sec": timeline.duration_sec, "_frame_timeline": timeline}
            frames = [2, 4, 6]
            for backend in ("opencv", "ffmpeg"):
                sampled = sample_interval(source, frames, 999, decoder=backend, timeline=timeline)
                self.assertEqual([sample.timestamp_sec for sample in sampled], [.08, .9, 1.8])
                for sample in sampled:
                    image = cv2.imdecode(np.frombuffer(sample.jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
                    self.assertAlmostEqual(float(image.mean()), sample.frame * 30, delta=5)
            decoded = decode_candidate({"candidate_id": "x", "start_sec": .04, "end_sec": 1.95}, metadata, {"fps": 2})
            self.assertEqual(decoded.frame_indices.tolist(), [1, 4, 5, 6])
            np.testing.assert_allclose(decoded.timestamps_sec, [.04, .9, 1.1, 1.8])
            output = root / "outputs"
            output.mkdir()
            record = process_video({"video_id": "x"}, root, output,
                                   {"video_extensions": [".mp4"], "compute_sha256": False, "scene_detection": {"enabled": False},
                                    "sampling": {"fps": 2}, "audio": {"enabled": False}}, False, False)
            self.assertEqual(record["timebase_version"], "pts.v1")
            persisted = json.loads((output / "x/metadata.json").read_text(encoding="utf-8"))
            self.assertNotIn("_frame_timeline", persisted)
            attach_frame_timeline(persisted, output / "x")
            self.assertEqual(persisted["frame_count"], timeline.frame_count)

    def test_debug_video_uses_pts_for_forced_extra_frames(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = self.images(root, 7)
            for index in (1, 2, 4, 5):
                paths[index].unlink()
            output = root / "preview.mp4"
            _encode_images(root, output, 2, irregular(), 7)
            data = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
                              "format=duration:frame=best_effort_timestamp_time", "-of", "json", str(output)]))
            self.assertAlmostEqual(float(data["format"]["duration"]), 2, places=3)
            self.assertEqual([float(frame["best_effort_timestamp_time"]) for frame in data["frames"]], [0, .5, 1.8, 2])


if __name__ == "__main__":
    unittest.main()
