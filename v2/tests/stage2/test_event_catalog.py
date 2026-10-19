"""CPU-only contract tests for shared visual facts and text-only selection."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from video_highlight.common.exceptions import ArtifactValidationError
from video_highlight.common.frame_timeline import FrameTimeline
from video_highlight.stage2_coarse_highlight.event_catalog import (
    build_global_prompts, catalog_to_analysis, catalogs_to_analyses,
    event_catalog_schema_for_segment, global_selection_schema,
    parse_event_catalog, parse_global_selection,
)
from video_highlight.stage2_coarse_highlight.pipeline import _select_global_events
from video_highlight.stage2_coarse_highlight.qwen_adapter import ModelResponse, OpenAIQwenBackend
from video_highlight.stage2_coarse_highlight.response_parser import ResponseParseError
from video_highlight.stage2_coarse_highlight.segment_loader import LoadedSegment


def make_segment(segment_id=4):
    timeline = FrameTimeline(np.array([0., .04, .10, .22, .25, .40, .73, 1.]))
    samples = [{"sample_id": 90 + i, "original_frame": f,
                "timestamp_sec": timeline.frame_time(f), "scene_id": 0}
               for i, f in enumerate((1, 3, 5))]
    return LoadedSegment("test", segment_id, 0., 1., [0], samples,
                         [Path("unused.jpg")] * 3, [], [], [], {"_frame_timeline": timeline})


def event(event_id="a", start=0, end=1, peak=1):
    return {"event_id": event_id, "summary": "visible action", "subject": "dog",
            "category": "action_peak", "reason": "visible outcome",
            "highlight_score": .8, "completeness_score": .75,
            "start_index": start, "end_index": end, "peak_index": peak,
            "observed_result": "dog arrives", "uncertainty": None}


def catalog(segment=None):
    return parse_event_catalog(json.dumps({"events": [event(), event("b", 2, 2, 2)],
        "local_recommendations": ["a"]}), segment or make_segment(), {})


PROMPTS = {"global_system_prompt": "Select facts only", "global_user_template": "{video_id}\n{event_table}"}


class EventCatalogContractTests(unittest.TestCase):
    def test_indices_map_through_real_pts_not_seconds_or_next_sample(self):
        record = catalog()
        first = record["events"][0]
        self.assertEqual(first["candidate"]["start_sec"], .04)
        self.assertEqual(first["candidate"]["end_sec"], .25)
        self.assertEqual(first["peak_pts_sec"], .22)
        self.assertEqual(first["peak_frame"], 3)
        self.assertEqual(first["peak_sample_id"], 91)
        self.assertEqual(record["events"][1]["candidate"]["end_sec"], .73)
        self.assertEqual(record["local_global_recommendations"], ["segment:4:event:a"])

    def test_unrecommended_fact_survives_and_selected_candidate_is_immutable_copy(self):
        record = catalog()
        before = deepcopy(record)
        local = catalog_to_analysis(record)
        global_selected = catalog_to_analysis(record, ["segment:4:event:b"])
        self.assertEqual(len(record["events"]), 2)
        self.assertEqual(local["candidates"][0]["candidate_index"], 0)
        self.assertEqual(global_selected["candidates"][0], record["events"][1]["candidate"])
        self.assertEqual(global_selected["candidates"][0]["candidate_index"], 1)
        global_selected["candidates"][0]["reason"] = "changed downstream"
        self.assertEqual(record, before)

    def test_global_ids_separate_repeated_local_ids_across_windows(self):
        records = [catalog(make_segment(4)), catalog(make_segment(5))]
        selected = ["segment:5:event:a", "segment:4:event:b"]
        analyses = catalogs_to_analyses(records, selected)
        self.assertEqual([a["segment_id"] for a in analyses], [4, 5])
        self.assertEqual([a["candidates"][0]["candidate_index"] for a in analyses], [1, 0])
        with self.assertRaises(ResponseParseError):
            catalog_to_analysis(records[0], ["segment:5:event:a"])
        with self.assertRaises(ResponseParseError):
            catalogs_to_analyses([records[0], records[0]], selected)
        other = deepcopy(records[1]); other["video_id"] = "other"
        with self.assertRaises(ResponseParseError):
            global_selection_schema([records[0], other])

    def test_schema_uses_input_enums_and_does_not_cap_event_recall(self):
        schema = event_catalog_schema_for_segment(make_segment())["json_schema"]["schema"]
        self.assertNotIn("maxItems", schema["properties"]["events"])
        props = schema["properties"]["events"]["items"]["properties"]
        for field in ("start_index", "peak_index", "end_index"):
            self.assertEqual(props[field]["enum"], [0, 1, 2])

    def test_schema_avoids_vllm_unsupported_uniqueitems_but_parser_enforces_ids(self):
        empty = parse_event_catalog('{"events":[],"local_recommendations":[]}', make_segment(), {})
        schemas = [event_catalog_schema_for_segment(make_segment()),
                   global_selection_schema([catalog()]), global_selection_schema([empty])]
        def assert_supported(value):
            if isinstance(value, dict):
                self.assertNotIn("uniqueItems", value)
                for nested in value.values(): assert_supported(nested)
            elif isinstance(value, list):
                for nested in value: assert_supported(nested)
        for schema in schemas: assert_supported(schema)
        with self.assertRaises(ResponseParseError):
            parse_global_selection('{"selected_event_ids":["segment:4:event:a","segment:4:event:a"]}', [catalog()])

    def test_malformed_visual_facts_cannot_be_silently_repaired(self):
        for field, value in (("start_index", True), ("end_index", 3),
                             ("peak_index", 2), ("highlight_score", float("nan")),
                             ("completeness_score", True), ("start_index", .5),
                             ("summary", ""), ("event_id", " a "), ("category", "invented")):
            with self.subTest(field=field, value=value):
                bad = event(); bad[field] = value
                with self.assertRaises(ResponseParseError):
                    parse_event_catalog(json.dumps({"events": [bad], "local_recommendations": []}), make_segment(), {})
        for modification in (lambda e: e.pop("observed_result"), lambda e: e.update(start_sec=.04)):
            bad = event(); modification(bad)
            with self.assertRaises(ResponseParseError):
                parse_event_catalog(json.dumps({"events": [bad], "local_recommendations": []}), make_segment(), {})

    def test_duplicate_or_unknown_ids_and_json_keys_are_rejected(self):
        for payload in ({"events": [event(), event()], "local_recommendations": []},
                        {"events": [event()], "local_recommendations": ["missing"]},
                        {"events": [event()], "local_recommendations": ["a", "a"]}):
            with self.assertRaises(ResponseParseError):
                parse_event_catalog(json.dumps(payload), make_segment(), {})
        with self.assertRaises(ResponseParseError):
            parse_event_catalog('{"events":[],"events":[],"local_recommendations":[]}', make_segment(), {})

    def test_text_can_only_select_existing_ids_and_empty_selection_is_valid(self):
        records = [catalog()]
        self.assertEqual(parse_global_selection('{"selected_event_ids":[]}', records), [])
        for payload in ({"selected_event_ids": ["segment:4:event:missing"]},
                        {"selected_event_ids": ["segment:4:event:a"] * 2},
                        {"selected_event_ids": [True]},
                        {"selected_event_ids": [], "start_index": 2}):
            with self.assertRaises(ResponseParseError):
                parse_global_selection(json.dumps(payload), records)
        empty = parse_event_catalog('{"events":[],"local_recommendations":[]}', make_segment(), {})
        self.assertEqual(global_selection_schema([empty])["json_schema"]["schema"]["properties"]["selected_event_ids"]["maxItems"], 0)
        self.assertFalse(catalog_to_analysis(empty)["has_highlight"])

    def test_text_input_exposes_all_facts_without_local_recommendation_anchor(self):
        system, user = build_global_prompts([catalog()], PROMPTS)
        self.assertEqual(system, "Select facts only")
        facts = json.loads(user.split("\n", 1)[1])
        self.assertEqual(len(facts[0]["events"]), 2)
        self.assertNotIn("local_recommendations", user)
        self.assertNotIn("image_url", user)
        self.assertIn('"end_sec":0.25', user)


class TextSelectionIntegrationTests(unittest.TestCase):
    def test_retry_records_every_response_and_cache_never_reissues_call(self):
        records = [catalog()]
        backend = Mock()
        backend.analyze_text.side_effect = [
            ModelResponse('{"selected_event_ids":["unknown"]}', None, "bad", "m", "stop", {"total_tokens": 10}),
            ModelResponse('{"selected_event_ids":["segment:4:event:b"]}', None, "ok", "m", "stop", {"total_tokens": 12})]
        config = {"generation": {"max_tokens": 4096}, "api": {"model": "m"}, "parsing": {"retries": 1}}
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            self.assertEqual(_select_global_events(records, directory, backend, config, PROMPTS), ["segment:4:event:b"])
            self.assertEqual(backend.analyze_text.call_count, 2)
            self.assertEqual(len((directory / "global_selection_raw_responses.jsonl").read_text(encoding="utf-8").splitlines()), 2)
            _select_global_events(records, directory, backend, config, PROMPTS)
            self.assertEqual(backend.analyze_text.call_count, 2)
            mutated = deepcopy(records); mutated[0]["events"][1]["reason"] = "changed fact"
            with self.assertRaises(ArtifactValidationError):
                _select_global_events(mutated, directory, backend, config, PROMPTS)

    def test_text_backend_has_no_media_and_keeps_generation_budget(self):
        backend = OpenAIQwenBackend.__new__(OpenAIQwenBackend)
        backend.model = "test"
        backend.generation_config = {"max_tokens": 4096, "temperature": 0., "top_p": .9,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": True},
                           "thinking_token_budget": 1024, "mm_processor_kwargs": {"do_sample_frames": False}}}
        # The adapter constructor is deliberately bypassed: no network client or model is started.
        message = SimpleNamespace(content='{"selected_event_ids":[]}', reasoning_content="reason")
        response = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                                   usage=None, id="id", model="test")
        backend.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=Mock(return_value=response))))
        result = backend.analyze_text("system", "facts", {"type": "json_object"})
        sent = backend.client.chat.completions.create.call_args.kwargs
        self.assertEqual(sent["messages"][1]["content"], "facts")
        self.assertEqual(sent["max_tokens"], 4096)
        self.assertEqual(sent["extra_body"]["thinking_token_budget"], 1024)
        self.assertNotIn("mm_processor_kwargs", sent["extra_body"])
        self.assertNotIn("media_io_kwargs", sent["extra_body"])
        self.assertEqual(result.text, '{"selected_event_ids":[]}')


if __name__ == "__main__":
    unittest.main()
