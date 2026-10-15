"""Regression for losing the last sample during CFR conversion and server caps."""

from __future__ import annotations

import base64
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from video_highlight.common.atomic_io import write_json
from video_highlight.common.exceptions import ArtifactValidationError
from video_highlight.stage2_coarse_highlight.pipeline import process_video
from video_highlight.stage2_coarse_highlight.qwen_adapter import OpenAIQwenBackend, video_request_extra_body
from video_highlight.stage2_coarse_highlight.segment_loader import LoadedSegment, LoadedVideo, load_segment
from video_highlight.stage2_coarse_highlight.video_payload import _encode_frames, playback_plan, prepare_video_payload


def make_segment(root: Path, count=32, start=0.0, duration=15.6, offsets=None):
    if offsets is None:
        offsets = [i * .5 for i in range(count)]
        if count == 32:
            offsets[1] = .52
            offsets[-1] = 15.52
    paths = [root / f"{i:03}.jpg" for i in range(count)]
    for i, path in enumerate(paths):
        Image.new("RGB", (8, 6), (i * 3 % 256, i * 7 % 256, i * 11 % 256)).save(path)
    samples = [{"sample_id": i, "timestamp_sec": start + t, "image_path": paths[i].name}
               for i, t in enumerate(offsets)]
    return LoadedSegment("76", 0, start, start + duration, [], samples, paths, [], [], [], {})


class JpegVideoPayloadTests(unittest.TestCase):
    def test_76_keeps_every_selected_image_once_with_true_pts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            segment = make_segment(root)
            indices, _ = playback_plan(segment, 2.)
            self.assertEqual(indices, [0, 0, *range(1, 31)])
            with self.assertRaisesRegex(ArtifactValidationError, "jpeg_sequence"):
                _encode_frames(segment, {"fps": 2.}, root)
            result = prepare_video_payload(segment, {}, root / "unused")
            parts = result.content_item["video_url"]["url"].removeprefix("data:video/jpeg;base64,").split(",")
            self.assertEqual(len(parts), 32)
            self.assertEqual([base64.b64decode(part, validate=True) for part in parts],
                             [path.read_bytes() for path in segment.frame_paths])
            self.assertEqual(len(set(parts)), 32)
            self.assertEqual(result.descriptor["encoded_source_sample_ids"], list(range(32)))
            self.assertFalse((root / "unused").exists())
            metadata = result.media_io_kwargs["video"]
            self.assertEqual(metadata["num_frames"], -1)
            self.assertFalse(metadata["do_sample_frames"])
            self.assertEqual(metadata["duration"], 15.6)
            self.assertEqual(metadata["frames_indices"][1] / metadata["fps"], .52)
            self.assertEqual(metadata["frames_indices"][-1] / metadata["fps"], 15.52)

    def test_long_capped_window_sends_all_64_without_server_default_32_limit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            segment = make_segment(root, 80, start=10., duration=40., offsets=[.13 + i * .5 for i in range(80)])
            video = LoadedVideo("76", root, {}, [], [], {i: row for i, row in enumerate(segment.samples)}, [], [], [])
            selected = load_segment(video, {"segment_id": 0, "start_sec": 10., "end_sec": 50.,
                                            "scene_ids": [], "sample_ids": list(range(80))}, 64)
            result = prepare_video_payload(selected, {}, root)
            self.assertEqual(result.descriptor["encoded_frame_count"], 64)
            self.assertEqual(result.descriptor["encoded_source_sample_ids"], [row["sample_id"] for row in selected.samples])
            meta = result.media_io_kwargs["video"]
            self.assertEqual(meta["num_frames"], -1)
            np.testing.assert_allclose(np.array(meta["frames_indices"]) / meta["fps"],
                                       [row["timestamp_sec"] - 10. for row in selected.samples], atol=5e-7)
            self.assertEqual(meta["duration"], 40.)

    def test_reject_bad_images_and_oversized_request(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            segment = make_segment(root)
            with self.assertRaisesRegex(ArtifactValidationError, "max_payload_mib"):
                prepare_video_payload(segment, {"max_payload_mib": .001}, root)
            Image.new("RGB", (10, 6)).save(segment.frame_paths[-1])
            with self.assertRaisesRegex(ArtifactValidationError, "尺寸"):
                prepare_video_payload(segment, {}, root)
            segment.frame_paths[-1].write_bytes(b"broken")
            with self.assertRaisesRegex(ArtifactValidationError, "无效 JPEG"):
                prepare_video_payload(segment, {}, root)

    def test_actual_http_sends_frame_metadata_and_protects_from_old_sampling_settings(self):
        backend = OpenAIQwenBackend.__new__(OpenAIQwenBackend)
        backend.model = "mock"
        backend.generation_config = {"extra_body": {
            "mm_processor_kwargs": {"fps": 2., "num_frames": 32, "do_sample_frames": True},
            "media_io_kwargs": {"video": {"num_frames": 32}, "audio": {"sample_rate": 16000}},
            "thinking_token_budget": 1024}}
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"),
                                   finish_reason="stop")], usage=None, id="mock", model="mock")
        create = Mock(return_value=response)
        backend.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        media = {"video": {"num_frames": -1, "fps": 1000000., "frames_indices": [0, 520000],
                           "do_sample_frames": False, "duration": 1., "total_num_frames": 1000000}}
        backend.analyze("s", "u", {"type": "video_url", "video_url": {"url": "data:video/jpeg;base64,test"}},
                        None, media_io_kwargs=media)
        actual = create.call_args.kwargs["extra_body"]
        self.assertEqual(actual["media_io_kwargs"]["video"], media["video"])
        self.assertEqual(actual["media_io_kwargs"]["audio"], {"sample_rate": 16000})
        self.assertEqual(actual["mm_processor_kwargs"], {"do_sample_frames": False})
        self.assertEqual(backend.generation_config["extra_body"]["media_io_kwargs"]["video"]["num_frames"], 32)

    def test_resume_refuses_old_success_and_partial_results_before_model_call(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            backend = Mock()
            for target in (root / "76", root / ".76.inprogress"):
                target.mkdir()
                marker = "_SUCCESS.json" if target.name == "76" else "timebase.json"
                write_json(target / marker, {"status": "success", "timebase_version": "pts.v1"})
                with self.assertRaisesRegex(ArtifactValidationError, "传输版本"):
                    process_video(root / "unused", "76", root, backend, {}, {}, resume=True, overwrite=False)
                (target / marker).unlink()
                target.rmdir()
            backend.analyze.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("transformers") and importlib.util.find_spec("torchvision"),
                         "optional local Transformers processor dependencies")
    def test_real_qwen_processor_preserves_pixels_and_pts_clock_without_model_inference(self):
        from transformers.models.qwen3_vl import Qwen3VLProcessor, Qwen3VLVideoProcessor
        from transformers.video_utils import VideoMetadata
        with tempfile.TemporaryDirectory() as temp:
            segment = make_segment(Path(temp))
            result = prepare_video_payload(segment, {}, temp)
            args = result.media_io_kwargs["video"]
            meta = VideoMetadata(total_num_frames=args["total_num_frames"], fps=args["fps"],
                                 frames_indices=args["frames_indices"], duration=args["duration"])
            pixels = np.stack([np.asarray(Image.open(path).convert("RGB")) for path in segment.frame_paths])
            kwargs = video_request_extra_body(None, result.media_io_kwargs)["mm_processor_kwargs"]
            processor = Qwen3VLVideoProcessor()
            frames, info = processor._decode_and_sample_videos([pixels], [meta], **kwargs,
                                                              sample_indices_fn=lambda _: self.fail("sampled again"))
            self.assertEqual(frames[0].shape[0], 32)
            np.testing.assert_array_equal(frames[0], pixels)
            times = Qwen3VLProcessor._calculate_timestamps(None, list(info[0].frames_indices), info[0].fps, 2)
            expected = [(segment.samples[i]["timestamp_sec"] + segment.samples[i+1]["timestamp_sec"]) / 2
                        for i in range(0, 32, 2)]
            np.testing.assert_allclose(times, expected, atol=5e-7)


if __name__ == "__main__":
    unittest.main()
