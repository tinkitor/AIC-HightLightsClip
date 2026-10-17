"""Stage 2 的响应解析、候选合并和 mock 流水线测试。"""

from __future__ import annotations

import json
import re
import base64
import sys
import tempfile
import unittest
from unittest.mock import patch
from dataclasses import replace

import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from video_highlight.common.atomic_io import write_json, write_jsonl
from video_highlight.common.frame_timeline import FrameTimeline
from video_highlight.common.exceptions import ArtifactValidationError, ExternalToolError
from video_highlight.stage2_coarse_highlight.candidate_merger import merge_candidates
from video_highlight.stage2_coarse_highlight.pipeline import _request_segment, run_stage2
from video_highlight.stage2_coarse_highlight.response_parser import parse_response, ResponseParseError
from video_highlight.stage2_coarse_highlight.boundary_refiner import sample_boundary, parse_selection, parse_frame_decision, denoise_decisions, refine_candidates, decode_frames
from video_highlight.stage2_coarse_highlight.qwen_adapter import ModelResponse, ModelResponseError
from video_highlight.stage2_coarse_highlight.prompt_builder import output_schema_for_segment
from video_highlight.stage2_coarse_highlight.multimodal_context import build_multimodal_context
from video_highlight.stage3_boundary_refine.frame_mapper import map_passthrough
from video_highlight.stage2_coarse_highlight.segment_loader import LoadedSegment
from video_highlight.stage2_coarse_highlight.video_payload import prepare_video_payload


def make_segment() -> LoadedSegment:
    sample = {
        "sample_id": 0,
        "timestamp_sec": 10.0,
        "original_frame": 300,
        "scene_id": 0,
        "image_path": "coarse_frames/000000.jpg",
    }
    samples = [{**sample, "sample_id": i, "original_frame": f, "timestamp_sec": f / 30}
               for i, f in enumerate((330, 389, 396, 434))]
    return LoadedSegment("0", 0, 10.0, 15.0, [0], samples, [Path("frame.jpg")] * 4, [], [], [],
                         {"source_path": "0.mp4", "_frame_timeline": FrameTimeline(np.arange(451) / 30)})


class ResponseParserTests(unittest.TestCase):
    def test_truncated_window_is_persisted_before_error_even_when_normal_logging_disabled(self):
        response = ModelResponse('{"candidates":[', 'reasoning\n完整思考', 'id', 'model', 'length',
                                 {"completion_tokens": 9192}, {"custom": "full envelope"})
        class Backend:
            calls = 0
            def analyze(self, *args, **kwargs):
                self.calls += 1
                raise ModelResponseError("truncated", response)
        backend = Backend()
        config = {"video_input": {"mode": "url", "url_template": "http://media/{video_id}"},
                  "generation": {"max_tokens": 9192}, "parsing": {"retries": 2},
                  "runtime": {"persist_raw_responses": False, "persist_request_descriptors": False}}
        prompts = {"system_prompt": "s", "user_template": "{frame_timeline}"}
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            with self.assertRaises(ModelResponseError):
                _request_segment(make_segment(), directory, backend, config, prompts)
            self.assertEqual(backend.calls, 1)
            raw = json.loads((directory / "raw_responses.jsonl").read_text(encoding="utf-8"))
            failure = json.loads((directory / "failed_responses/segment_000000_attempt_00.json").read_text(encoding="utf-8"))
            for name, value in response.to_dict().items():
                self.assertEqual(raw[name], value)
                self.assertEqual(failure[name], value)
            self.assertEqual(failure["request"]["generation"]["max_tokens"], 9192)

    def test_fenced_json_and_absolute_mapping(self) -> None:
        text = """```json
        {"has_highlight":true,"candidates":[
          {"summary":"goal","highlight_score":0.9,"completeness_score":0.8,
           "start_index":0,"end_index":1,"subject":"player",
           "category":"action_peak","reason":"result"},
          {"summary":"reaction","highlight_score":0.7,"completeness_score":0.6,
           "start_index":2,"end_index":3,"subject":null,
           "category":"emotion_peak","reason":"reaction"}
        ]}
        ```"""
        result = parse_response(text, make_segment(), {"clamp_out_of_range_times": True})
        self.assertTrue(result["has_highlight"])
        self.assertEqual(len(result["candidates"]), 2)
        self.assertEqual(result["candidates"][0]["start_sec"], 11.0)
        self.assertEqual(result["candidates"][0]["end_sec"], 13.0)
        self.assertEqual(result["candidates"][0]["evidence_sample_ids"], [0, 1])
        self.assertEqual(result["candidates"][1]["candidate_index"], 1)

    def test_no_highlight_has_empty_candidates(self) -> None:
        result = parse_response(
            '{"has_highlight":false,"candidates":[]}',
            make_segment(),
            {"clamp_out_of_range_times": True},
        )
        self.assertFalse(result["has_highlight"])
        self.assertEqual(result["candidates"], [])


class CandidateMergerTests(unittest.TestCase):
    def test_overlapping_candidates_merge(self) -> None:
        base = {
            "video_id": "0",
            "candidate_id": "raw",
            "coarse_score": 0.7,
            "semantic_score": 0.7,
            "event_score": 0.7,
            "audio_score": 0.2,
            "quality_score": 0.5,
            "stability_score": 0.5,
            "source_segment_ids": [0],
            "subject": "a",
            "category": "x",
            "reason": "r",
        }
        left = {**base, "start_sec": 1.0, "end_sec": 4.0}
        right = {**base, "start_sec": 4.5, "end_sec": 7.0, "source_segment_ids": [1]}
        result = merge_candidates("0", [left, right], 10.0, {
            "expand_before_sec": 0.0, "expand_after_sec": 0.0, "max_merge_gap_sec": 1.0, "min_duration_sec": 0.5
        })
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["source_segment_ids"], [0, 1])


class VideoPayloadTests(unittest.TestCase):
    def test_url_template(self) -> None:
        result = prepare_video_payload(make_segment(), {
            "mode": "url",
            "url_template": "http://media/{video_id}?start={start_ms}&end={end_ms}",
            "allowed_url_schemes": ["http"],
        }, Path("unused"))
        self.assertEqual(result.descriptor["url"], "http://media/0?start=10000&end=15000")


class MockPipelineTests(unittest.TestCase):
    def test_mock_pipeline_persists_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video_dir = root / "stage1/videos/0"
            (video_dir / "coarse_frames").mkdir(parents=True)
            from PIL import Image
            Image.new("RGB", (8, 6)).save(video_dir / "coarse_frames/000000.jpg")
            write_json(video_dir / "metadata.json", {"video_id": "0", "duration_sec": 5.0, "source_path": "0.mp4", "fps": 2.0, "frame_count": 10})
            FrameTimeline(np.arange(11) / 2).save(video_dir / "frame_timeline.npz")
            write_jsonl(video_dir / "scenes.jsonl", [{"scene_id": 0, "start_sec": 0.0, "end_sec": 5.0}])
            write_jsonl(video_dir / "sample_map.jsonl", [{
                "sample_id": i, "timestamp_sec": i / 2, "original_frame": i, "scene_id": 0,
                "image_path": "coarse_frames/000000.jpg"
            } for i in range(10)])
            write_jsonl(video_dir / "segments.jsonl", [{
                "segment_id": 0, "start_sec": 0.0, "end_sec": 5.0, "sample_ids": list(range(10)), "scene_ids": [0]
            }])
            for name in ("audio_events.jsonl", "audio_timeline.jsonl", "asr.jsonl"):
                write_jsonl(video_dir / name, [])
            write_json(video_dir / "_SUCCESS.json", {"status": "success", "timebase_version": "pts.v1"})
            config = {
                "api": {"healthcheck_on_start": False, "model": "mock", "base_url": "mock"},
                "generation": {},
                "boundary_refinement": {"enabled": False},
                "runtime": {"backend": "mock", "video_workers": 2, "persist_request_descriptors": True, "persist_raw_responses": True},
                "video_input": {"mode": "jpeg_sequence"},
                "context": {"max_frames": 64},
                "parsing": {"retries": 0, "clamp_out_of_range_times": True},
                "scoring": {"weights": {"semantic": 0.4, "event": 0.2, "audio": 0.15, "quality": 0.15, "stability": 0.1}, "neutral_quality_score": 0.5, "neutral_stability_score": 0.5, "min_candidate_score": 0.1},
                "merging": {"expand_before_sec": 0.0, "expand_after_sec": 0.0, "max_merge_gap_sec": 1.0, "min_duration_sec": 0.5},
            }
            prompts = {"system_prompt": "system", "user_template": "{video_id} {segment_id} {segment_start_sec} {segment_end_sec} {segment_duration_sec} {visual_fps} {frame_timeline} {audio_events} {audio_timeline} {asr_timeline}"}
            summary = run_stage2(root / "stage1", root / "stage2", config, prompts, strict=True)
            candidates = [json.loads(line) for line in (root / "stage2/videos/0/candidates.jsonl").read_text(encoding="utf-8").splitlines()]
            subject_hints = [json.loads(line) for line in (root / "stage2/videos/0/subject_hints.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(summary["success_count"], 1)
            self.assertEqual(len(candidates), 2)
            self.assertEqual(candidates[0]["start_sec"], 1.0)
            self.assertEqual(candidates[1]["start_sec"], 3.5)
            self.assertTrue(all("subject_point" not in row for row in candidates))
            self.assertTrue(all("subject_point" not in row for row in subject_hints))
            request = json.loads((root / "stage2/videos/0/requests.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(request["video"]["mode"], "jpeg_sequence")
            self.assertEqual(request["media_io_kwargs"]["video"]["num_frames"], -1)
            self.assertFalse(request["mm_processor_kwargs"]["do_sample_frames"])
            self.assertNotIn("base64", json.dumps(request))
            resumed = run_stage2(root / "stage1", root / "stage2", config, prompts, strict=True, resume=True)
            self.assertEqual(resumed["skipped_count"], 1)
            # 启用局部细化走完整流水线，Mock 的未知选择应保留原结果。
            import cv2
            source = root / "source.avi"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 2., (32, 24))
            self.assertTrue(writer.isOpened())
            for i in range(10):
                writer.write(np.full((24, 32, 3), i * 20, dtype=np.uint8))
            writer.release()
            write_json(video_dir / "metadata.json", {"video_id": "0", "duration_sec": 5.,
                       "source_path": str(source), "fps": 2., "frame_count": 10})
            config["boundary_refinement"]["enabled"] = True
            with self.assertRaisesRegex(ArtifactValidationError, "边界"):
                run_stage2(root / "stage1", root / "stage2", config, prompts, strict=True, resume=True)
            run_stage2(root / "stage1", root / "stage2_fine", config, prompts, strict=True)
            fine_root = root / "stage2_fine/videos/0"
            fine = [json.loads(line) for line in (fine_root / "candidates.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(fine, candidates)
            logs = [json.loads(line) for line in (fine_root / "boundary_refinements.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(sum(len(row["boundaries"]) for row in logs), 4)
            self.assertTrue(all(side["status"] == "fallback_uncertain" for row in logs for side in row["boundaries"].values()))
            self.assertFalse(list(fine_root.rglob("*.jpg")))


class FrameBoundaryTests(unittest.TestCase):
    def test_evidence_generated_from_boundaries_only_and_single_frame_deduplicated(self):
        segment = self.vfr_segment()
        payload = self.candidate_payload(1, 2)
        result = parse_response(json.dumps(payload), segment, {})["candidates"][0]
        self.assertEqual(result["evidence_sample_ids"], [12, 14])
        self.assertEqual(result["evidence_source"], "boundary_samples")
        # 即使旧响应残留证据字段，也不能覆盖程序生成的边界证据。
        payload["candidates"][0]["evidence_indices"] = [999]
        self.assertEqual(parse_response(json.dumps(payload), segment, {})["candidates"][0]["evidence_sample_ids"], [12, 14])
        single = parse_response(json.dumps(self.candidate_payload(2, 2)), segment, {})["candidates"][0]
        self.assertEqual(single["evidence_sample_ids"], [14])
        schema = output_schema_for_segment(segment)["json_schema"]["schema"]["properties"]["candidates"]["items"]
        self.assertNotIn("evidence_indices", schema["properties"])
        self.assertNotIn("evidence_indices", schema["required"])

    def test_denoise_removes_outliers_before_filling_gaps_without_mutating_raw(self):
        timeline = FrameTimeline(np.arange(18) / 8)
        for raw_indices, expected in (([0] + list(range(9, 17)), list(range(9, 17))),
                                      (list(range(13)) + [14], list(range(13))),
                                      ([4, 5, 6, 8, 9, 10], list(range(4, 11)))):
            original = [i in raw_indices for i in range(17)]
            before = original.copy()
            output = denoise_decisions(original, list(range(17)), timeline, 1., "start")
            self.assertEqual(original, before)
            self.assertEqual(output["selected_indices"], expected)
            self.assertEqual([i for i, value in enumerate(output["filtered_kept"]) if value], expected)

    def test_denoise_chooses_longest_then_nearest_boundary_using_pts(self):
        timeline = FrameTimeline(np.array([0., .02, .04, .05, .51, .71, .9, 1., 1.1, 1.2]))
        frames = list(range(9))
        mask = [i in (0, 1, 4, 5) for i in frames]
        self.assertEqual(denoise_decisions(mask, frames, timeline, .52, "start")["selected_indices"], [4, 5])
        # 同样两段，终点距离按最后保留帧的下一帧PTS计算。
        self.assertEqual(denoise_decisions(mask, frames, timeline, .05, "end")["selected_indices"], [0, 1])
        mask[6] = True
        self.assertEqual(denoise_decisions(mask, frames, timeline, 0., "start")["selected_indices"], [4, 5, 6])

    def test_denoise_preserves_single_frame_and_unknown_fallback(self):
        timeline = FrameTimeline(np.arange(6) / 8)
        for mask, expected in (([False, False, True, False, False], [2]),
                               ([False] * 5, []), ([True, None, True, False, False], None)):
            result = denoise_decisions(mask, list(range(5)), timeline, .2, "start")
            self.assertEqual(result["selected_indices"], expected)
            if expected is None:
                self.assertEqual(result["filtered_kept"], mask)
                self.assertEqual(result["status"], "skipped_unknown")

    def test_noisy_single_frame_outputs_refine_instead_of_discontinuity_fallback(self):
        import io
        from PIL import Image
        stream = io.BytesIO()
        Image.new("RGB", (32, 24)).save(stream, format="JPEG")
        timeline = FrameTimeline(np.arange(151) / 25)
        candidate = {"candidate_id": "noise", "video_id": "0", "start_sec": 2., "end_sec": 4.,
                     "subject": "dog", "reason": "running"}

        class Backend:
            def analyze(self, system, prompt, video, **kwargs):
                index = int(re.search(r"index=(\d+)", prompt).group(1))
                keep = index == 0 or index >= 9 if "本次细化起点" in prompt else index <= 12 or index == 14
                return ModelResponse(json.dumps({"keep": keep}), None, None, "test", "stop", None)

        with tempfile.TemporaryDirectory() as temp, patch(
                "video_highlight.stage2_coarse_highlight.boundary_refiner.decode_frames",
                side_effect=lambda m, frames, s, q: {f: stream.getvalue() for f in frames}):
            result = refine_candidates([candidate], {"source_path": "unused.mp4", "_frame_timeline": timeline},
                                       Backend(), {}, Path(temp))
            log = json.loads((Path(temp) / "boundary_refinements.jsonl").read_text(encoding="utf-8"))
            start, end = log["boundaries"]["start"], log["boundaries"]["end"]
            self.assertEqual((start["status"], end["status"]), ("refined", "refined"))
            self.assertTrue(start["samples"][0]["kept"])
            self.assertTrue(start["samples"][0]["raw_kept"])
            self.assertFalse(start["samples"][0]["filtered_kept"])
            self.assertEqual(start["denoise"]["removed_isolated_indices"], [0])
            self.assertEqual(end["denoise"]["removed_isolated_indices"], [14])
            self.assertEqual(start["keep_indices"][0], 9)
            self.assertEqual(end["keep_indices"][-1], 12)

    def test_single_frame_decision_requires_boolean_or_unknown(self):
        for value in (True, False, None):
            self.assertIs(parse_frame_decision(json.dumps({"keep": value})), value)
        for payload in ({"keep": 1}, {"keep": "true"}, {"keep": []}, {"keep_indices": [0]}):
            with self.assertRaises(ResponseParseError):
                parse_frame_decision(json.dumps(payload))

    def test_index_13_maps_to_source_390_and_prompt_has_one_numbering_system(self):
        timeline = FrameTimeline(np.arange(631) * 1001 / 60000)
        segment = replace(make_segment(), start_sec=0, end_sec=timeline.duration_sec,
                          samples=[{"sample_id": 700 + i, "original_frame": i * 30,
                                    "timestamp_sec": timeline.frame_time(i * 30), "scene_id": 0}
                                   for i in range(21)], frame_paths=[Path("unused")] * 21,
                          metadata={"_frame_timeline": timeline})
        payload = self.candidate_payload(0, 13)
        result = parse_response(json.dumps(payload), segment, {})["candidates"][0]
        self.assertEqual(result["last_frame"], 390)
        self.assertEqual(result["end_sec"], timeline.frame_time(391))
        self.assertEqual(result["evidence_sample_ids"], [700, 713])
        context = build_multimodal_context(segment, {})["frame_timeline"]
        self.assertIn("index=13:", context)
        self.assertNotIn("frame_id", context)
        self.assertNotIn("sample_id", context)
        schema = output_schema_for_segment(segment)["json_schema"]["schema"]["properties"]["candidates"]["items"]["properties"]
        self.assertEqual(schema["end_index"]["enum"], list(range(21)))
        self.assertNotIn("evidence_indices", schema)
        with self.assertRaises(ResponseParseError):
            parse_response(json.dumps(self.candidate_payload(0, 390)), segment, {})

    def candidate_payload(self, start=1, end=2):
        return {"has_highlight": True, "candidates": [{"summary": "event", "highlight_score": .8,
                "completeness_score": .9, "start_index": start, "end_index": end,
                "subject": "player", "reason": "jump", "category": "action_peak"}]}

    def vfr_segment(self):
        timeline = FrameTimeline(np.array([0, .04, .11, .15, .29, .41]))
        segment = replace(make_segment(), start_sec=0, end_sec=.41,
                          samples=[{"sample_id": 10 + i, "original_frame": i, "timestamp_sec": timeline.frame_time(i)}
                                   for i in (0, 2, 4)], frame_paths=[Path("unused")] * 3,
                          metadata={"_frame_timeline": timeline, "fps": 999})
        return segment

    def test_vfr_pts_and_inclusive_last_frame_roundtrip_downstream(self):
        segment = self.vfr_segment()
        row = parse_response(json.dumps(self.candidate_payload()), segment, {})["candidates"][0]
        self.assertEqual((row["start_sec"], row["end_sec"]), (.11, .41))
        downstream = map_passthrough(row, segment.metadata)
        self.assertEqual((downstream["start_frame"], downstream["end_frame"]), (2, 5))
        single = parse_response(json.dumps(self.candidate_payload(2, 2)), segment, {})["candidates"][0]
        self.assertEqual((single["start_sec"], single["end_sec"]), (.29, .41))

    def test_reject_unseen_reversed_noninteger_and_legacy_times(self):
        for start, end in ((-1, 2), (2, 1), (True, 2), (1.0, 2), (1, 99)):
            with self.subTest(start=start, end=end), self.assertRaises(ResponseParseError):
                parse_response(json.dumps(self.candidate_payload(start, end)), self.vfr_segment(), {})
        legacy = self.candidate_payload()
        row = legacy["candidates"][0]
        del row["start_index"], row["end_index"]
        row.update(start_offset_sec=.11, end_offset_sec=.29)
        with self.assertRaises(ResponseParseError):
            parse_response(json.dumps(legacy), self.vfr_segment(), {})

    def test_8fps_sampling_clips_head_tail_and_never_uses_average_fps(self):
        timeline = FrameTimeline(np.arange(101) / 25)
        frames = sample_boundary(timeline, 2., 1., 8.)
        self.assertEqual(frames[0], 25)
        self.assertEqual(frames[-1], 75)
        self.assertIn(50, frames)
        self.assertLessEqual(len(frames), 19)
        for center in (0., 4.):
            frames = sample_boundary(timeline, center, 1., 8.)
            self.assertTrue(all(0 <= f < 100 and abs(timeline.frame_time(f) - center) <= 1 for f in frames))

    def test_frame_selection_empty_unknown_and_disjoint(self):
        frames = [3, 8, 12, 19]
        text = '{"keep_indices":[2,1]}'
        self.assertEqual(parse_selection(text, frames, "start"), 8)
        self.assertEqual(parse_selection(text, frames, "end"), 12)
        for text in ('{"keep_indices":null}', '{"keep_indices":[]}'):
            self.assertIsNone(parse_selection(text, frames, "start"))
        for keep in ([0, 2], [5], [True], [1, 1]):
            with self.assertRaises(ResponseParseError):
                parse_selection(json.dumps({"keep_indices": keep}), frames, "start")

    def test_end_window_uses_exclusive_pts_including_fractional_limit_and_eof(self):
        timeline = FrameTimeline(np.array([0., 1., 4.522189, 5.522189, 6.5065, 6.523189, 7.]))
        center = 5.522189
        frames = sample_boundary(timeline, center, 1., 8., side="end")
        self.assertEqual(frames[-1], 3)
        self.assertEqual(timeline.frame_time(frames[-1] + 1), 6.5065)
        # 旧实现会提供帧4，映射为6.523189秒，比上限多0.001秒。
        self.assertNotIn(4, frames)
        self.assertTrue(all(abs(timeline.frame_time(f + 1) - center) <= 1. + 1e-9 for f in frames))
        self.assertIn(2, frames)  # 粗终点对应的最后保留帧仍可选择。
        for center in (0., timeline.duration_sec):
            frames = sample_boundary(timeline, center, 1., 8., side="end")
            self.assertTrue(all(0 <= f < timeline.frame_count and
                                abs(timeline.frame_time(f + 1) - center) <= 1. + 1e-9 for f in frames))
        tail = sample_boundary(timeline, timeline.duration_sec, 1., 8., side="end")
        self.assertEqual(tail[-1], timeline.frame_count - 1)
        self.assertEqual(timeline.frame_time(tail[-1] + 1), timeline.duration_sec)

    def test_keep_all_end_samples_no_longer_falls_back_for_radius(self):
        import io
        from PIL import Image
        stream = io.BytesIO()
        Image.new("RGB", (32, 24)).save(stream, format="JPEG")
        timeline = FrameTimeline(np.arange(631) * 1001 / 60000)
        center = timeline.frame_time(331)
        candidate = {"candidate_id": "limit", "video_id": "0", "start_sec": 0., "end_sec": center,
                     "subject": "dog", "reason": "running"}

        class Backend:
            def analyze(self, *args, **kwargs):
                return ModelResponse('{"keep":true}', None, None, "test", "stop", None)

        with tempfile.TemporaryDirectory() as temp, patch(
                "video_highlight.stage2_coarse_highlight.boundary_refiner.decode_frames",
                side_effect=lambda m, frames, s, q: {f: stream.getvalue() for f in frames}):
            result = refine_candidates([candidate], {"source_path": "unused.mp4", "_frame_timeline": timeline},
                                       Backend(), {}, Path(temp))
            record = json.loads((Path(temp) / "boundary_refinements.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(record["boundaries"]["end"]["status"], "refined")
            self.assertGreater(result[0]["end_sec"], center)
            self.assertLessEqual(result[0]["end_sec"], center + 1. + 1e-9)

    def test_single_frame_requests_keep_semantics_and_resume_without_images(self):
        import io
        from PIL import Image
        timeline = FrameTimeline(np.arange(151) / 25)
        metadata = {"source_path": "unused.mp4", "_frame_timeline": timeline}
        candidate = {"candidate_id": "c1", "video_id": "0", "start_sec": 2., "end_sec": 4.,
                     "subject": "player", "reason": "jump", "coarse_score": .8}
        stream = io.BytesIO()
        Image.new("RGB", (32, 24)).save(stream, format="JPEG")
        calls = []

        class Backend:
            def analyze(self, system, prompt, video, response_format, enable_thinking=None):
                index = int(re.search(r"index=(\d+)", prompt).group(1))
                calls.append((prompt, video, response_format))
                keep = index >= 4 if "本次细化起点" in prompt else index <= 7
                return ModelResponse(json.dumps({"keep": keep}), None, None, "test", "stop", None)

        config = {"boundary_refinement": {"enabled": True}, "runtime": {}, "video_input": {}}
        with tempfile.TemporaryDirectory() as temp, patch(
                "video_highlight.stage2_coarse_highlight.boundary_refiner.decode_frames",
                side_effect=lambda m, frames, s, q: {f: stream.getvalue() for f in frames}) as decode:
            directory = Path(temp)
            rows = refine_candidates([candidate], metadata, Backend(), config, directory)
            self.assertEqual(len(calls), sum(len(sample_boundary(timeline, center, 1., 8., side=side))
                                                     for center, side in ((2., "start"), (4., "end"))))
            self.assertEqual(rows[0]["start_sec"], timeline.frame_time(sample_boundary(timeline, 2., 1., 8.)[4]))
            self.assertEqual(rows[0]["end_sec"], timeline.frame_time(sample_boundary(timeline, 4., 1., 8., side="end")[7] + 1))
            for name in ("subject", "reason", "coarse_score", "candidate_id"):
                self.assertEqual(rows[0][name], candidate[name])
            for prompt, image, schema in calls:
                self.assertIn("subject=player", prompt)
                self.assertIn("reason=jump", prompt)
                self.assertNotIn("frame_id", prompt)
                self.assertEqual(image["type"], "image_url")
                self.assertEqual(base64.b64decode(image["image_url"]["url"].split(",", 1)[1]), stream.getvalue())
                self.assertEqual(set(schema["json_schema"]["schema"]["properties"]), {"keep"})
            self.assertEqual([p.suffix for p in directory.iterdir()], [".jsonl"])
            persisted = (directory / "boundary_refinements.jsonl").read_text(encoding="utf-8")
            self.assertNotIn("base64", persisted)
            resumed = refine_candidates([candidate], metadata, Backend(), config, directory)
            self.assertEqual(resumed, rows)
            self.assertEqual(len(calls), sum(len(sample_boundary(timeline, center, 1., 8., side=side))
                                                     for center, side in ((2., "start"), (4., "end"))))
            self.assertEqual(decode.call_args.args[1], [])

    def test_sequential_decoder_matches_source_frame_ordinals(self):
        import cv2
        from PIL import Image
        import io
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "frames.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25., (32, 24))
            self.assertTrue(writer.isOpened())
            for i in range(20):
                writer.write(np.full((24, 32, 3), i * 10, dtype=np.uint8))
            writer.release()
            selected = decode_frames({"source_path": str(path)}, [0, 7, 19], 32, 90)
            for frame, data in selected.items():
                pixels = np.asarray(Image.open(io.BytesIO(data)))
                self.assertAlmostEqual(float(pixels.mean()), frame * 10, delta=3)

    def test_save_frames_writes_exact_model_inputs_with_selection_metadata(self):
        import io
        from PIL import Image
        stream = io.BytesIO()
        Image.new("RGB", (32, 24), "blue").save(stream, format="JPEG")
        jpeg = stream.getvalue()
        timeline = FrameTimeline(np.arange(151) / 25)
        candidate = {"candidate_id": "debug", "video_id": "0", "start_sec": 2., "end_sec": 4.,
                     "subject": "dog", "reason": "running"}
        metadata = {"source_path": "unused.mp4", "_frame_timeline": timeline}

        class Backend:
            calls = 0
            def analyze(self, *args, **kwargs):
                self.calls += 1
                index = int(re.search(r"index=(\d+)", args[1]).group(1))
                return ModelResponse(json.dumps({"keep": index in (4, 5)}), None, None, "test", "stop", None)

        backend = Backend()
        config = {"boundary_refinement": {"save_frames": True}}
        with tempfile.TemporaryDirectory() as temp, patch(
                "video_highlight.stage2_coarse_highlight.boundary_refiner.decode_frames",
                side_effect=lambda m, frames, s, q: {f: jpeg for f in frames}):
            directory = Path(temp)
            result = refine_candidates([candidate], metadata, backend, config, directory)
            log = json.loads((directory / "boundary_refinements.jsonl").read_text(encoding="utf-8"))
            count = 0
            for side, detail in log["boundaries"].items():
                self.assertEqual(detail["keep_indices"], [4, 5])
                for sample in detail["samples"]:
                    path = directory / sample["image_path"]
                    self.assertEqual(path.parent, directory / "boundary_frames/debug" / side)
                    self.assertEqual(path.read_bytes(), jpeg)
                    self.assertEqual(sample["kept"], sample["index"] in (4, 5))
                    self.assertEqual(sample["pts_sec"], timeline.frame_time(sample["frame_id"]))
                    count += 1
            self.assertEqual(len(list(directory.rglob("*.jpg"))), count)
            self.assertEqual(refine_candidates([candidate], metadata, backend, config, directory), result)
            self.assertEqual(backend.calls, count)

    def test_crossed_boundaries_and_api_failure_preserve_coarse_interval(self):
        import io
        from PIL import Image
        stream = io.BytesIO()
        Image.new("RGB", (32, 24)).save(stream, format="JPEG")
        timeline = FrameTimeline(np.arange(101) / 25)
        metadata = {"source_path": "unused.mp4", "_frame_timeline": timeline}
        candidate = {"candidate_id": "short", "video_id": "0", "start_sec": 1.5, "end_sec": 1.7,
                     "subject": "player", "reason": "jump"}

        class CrossedBackend:
            def analyze(self, system, prompt, video, response_format, enable_thinking=None):
                index = int(re.search(r"index=(\d+)", prompt).group(1))
                selected = len(sample_boundary(timeline, 1.5, 1., 8.)) - 2 if "本次细化起点" in prompt else 1
                return ModelResponse(json.dumps({"keep": index == selected}), None, None, "test", "stop", None)

        class FailedBackend:
            def analyze(self, *args, **kwargs):
                raise ExternalToolError("test service unavailable")

        for backend, expected in ((CrossedBackend(), "fallback_crossed_boundaries"), (FailedBackend(), "completed")):
            with self.subTest(backend=type(backend).__name__), tempfile.TemporaryDirectory() as temp, patch(
                    "video_highlight.stage2_coarse_highlight.boundary_refiner.decode_frames",
                    side_effect=lambda m, frames, s, q: {f: stream.getvalue() for f in frames}):
                result = refine_candidates([candidate], metadata, backend,
                                           {"boundary_refinement": {"save_frames": True}}, Path(temp))
                self.assertEqual(result, [candidate])
                record = json.loads((Path(temp) / "boundary_refinements.jsonl").read_text(encoding="utf-8"))
                self.assertEqual(record["status"], expected)
                for detail in record["boundaries"].values():
                    for sample in detail["samples"]:
                        self.assertTrue((Path(temp) / sample["image_path"]).is_file())
                        if isinstance(backend, FailedBackend):
                            self.assertIsNone(sample["kept"])


if __name__ == "__main__":
    unittest.main()
