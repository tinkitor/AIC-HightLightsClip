"""Regression for Qwen indexing already sampled vLLM arrays a second time."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from video_highlight.stage2_coarse_highlight.qwen_adapter import OpenAIQwenBackend, video_request_extra_body


class VideoRequestTests(unittest.TestCase):
    def test_disable_resampling_without_mutating_config_or_other_settings(self):
        configured = {"mm_processor_kwargs": {"fps": 2.0, "do_sample_frames": True},
                      "chat_template_kwargs": {"enable_thinking": True}, "thinking_token_budget": 1024}
        actual = video_request_extra_body(configured)
        self.assertFalse(actual["mm_processor_kwargs"]["do_sample_frames"])
        self.assertEqual(actual["mm_processor_kwargs"]["fps"], 2.0)
        self.assertEqual(actual["chat_template_kwargs"], configured["chat_template_kwargs"])
        self.assertEqual(actual["thinking_token_budget"], 1024)
        self.assertTrue(configured["mm_processor_kwargs"]["do_sample_frames"])

    def test_no_config_still_disables_second_sampling(self):
        self.assertEqual(video_request_extra_body(None), {"mm_processor_kwargs": {"do_sample_frames": False}})

    def test_actual_http_arguments_override_old_true_setting(self):
        backend = OpenAIQwenBackend.__new__(OpenAIQwenBackend)
        backend.model = "mock"
        backend.generation_config = {"extra_body": {"mm_processor_kwargs": {"fps": 2., "do_sample_frames": True}}}
        response = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content='{"has_highlight":false,"candidates":[]}', reasoning=None),
            finish_reason="stop")], usage=None, id="mock", model="mock")
        create = Mock(return_value=response)
        backend.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        backend.analyze("system", "user", {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,test"}}, None)
        kwargs = create.call_args.kwargs
        self.assertFalse(kwargs["extra_body"]["mm_processor_kwargs"]["do_sample_frames"])
        self.assertEqual(kwargs["extra_body"]["mm_processor_kwargs"]["fps"], 2.)

    @unittest.skipUnless(importlib.util.find_spec("transformers") and importlib.util.find_spec("torch")
                         and importlib.util.find_spec("torchvision"), "optional local Transformers processor dependencies")
    def test_video_76_metadata_reproduces_out_of_bounds_without_model_inference(self):
        try:
            from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
            from transformers.video_utils import VideoMetadata
        except ImportError as error:
            self.skipTest(str(error))
        processor = Qwen3VLVideoProcessor()
        video = np.zeros((31, 4, 4, 3), dtype=np.uint8)

        def metadata():
            return VideoMetadata(total_num_frames=32, fps=32 / 15.6, duration=15.6,
                                 frames_indices=[*range(15), *range(16, 32)])

        sample_fn = lambda metadata: processor.sample_frames(metadata, fps=2.)
        with self.assertRaises(IndexError):
            processor._decode_and_sample_videos([video], [metadata()], do_sample_frames=True,
                                                sample_indices_fn=sample_fn)
        config = video_request_extra_body({"mm_processor_kwargs": {"fps": 2., "do_sample_frames": True}})
        frames, info = processor._decode_and_sample_videos(
            [video], [metadata()], do_sample_frames=config["mm_processor_kwargs"]["do_sample_frames"],
            sample_indices_fn=sample_fn)
        self.assertEqual(frames[0].shape[0], 31)
        self.assertEqual(list(info[0].frames_indices), [*range(15), *range(16, 32)])
        self.assertAlmostEqual(info[0].fps, 32 / 15.6)


if __name__ == "__main__":
    unittest.main()
