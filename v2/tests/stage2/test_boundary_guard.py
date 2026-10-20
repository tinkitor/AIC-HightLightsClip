import copy
import unittest

from video_highlight.stage2_coarse_highlight.boundary_guard import apply_boundary_guard


class BoundaryGuardTests(unittest.TestCase):
    def setUp(self):
        self.candidate = {"start_sec": 2.5, "end_sec": 4.533333, "reason": "cat", "coarse_score": .86}
        self.record = {"status": "completed", "result_times": {"start_sec": 2.4, "end_sec": 4.8}, "boundaries": {}}

    def test_short_refinement_restores_valid_coarse_without_mutation(self):
        self.record["result_times"] = {"start_sec": 3.266667, "end_sec": 3.533333}
        before = copy.deepcopy(self.record)
        result, log = apply_boundary_guard(self.candidate, self.record, {})
        self.assertEqual(result, self.candidate)
        self.assertEqual(log["guard"]["reasons"], ["below_min_duration"])
        self.assertEqual(self.record, before)
        self.assertEqual(log["pre_guard_result_times"], before["result_times"])

    def test_one_accepted_point_warns_without_overriding_valid_refinement(self):
        self.record["boundaries"] = {"start": {"status": "refined", "keep_indices": [3]}}
        result, log = apply_boundary_guard(self.candidate, self.record, {})
        self.assertEqual(result["start_sec"], 2.4)
        self.assertFalse(log["guard"]["applied"])
        self.assertIn("isolated_keep", log["guard"]["warnings"])
        self.record["result_times"]["start_sec"] = 2.5
        result, log = apply_boundary_guard(self.candidate, self.record, {})
        self.assertFalse(log["guard"]["applied"])
        self.assertEqual(result["end_sec"], 4.8)

    def test_conflicts_only_compare_same_candidate_source_frame_and_raw_decisions(self):
        self.record["boundaries"] = {
            "start": {"samples": [{"frame_id": 105, "kept": False, "filtered_kept": True}]},
            "end": {"samples": [{"frame_id": 105, "kept": True}]}}
        result, log = apply_boundary_guard(self.candidate, self.record, {})
        self.assertEqual(result["start_sec"], 2.4)
        self.assertFalse(log["guard"]["applied"])
        self.assertIn("conflicting_frame_decisions", log["guard"]["warnings"])
        self.assertEqual(log["guard"]["conflicting_frames"], [105])
        self.record["boundaries"]["end"]["samples"][0]["frame_id"] = 106
        self.assertFalse(apply_boundary_guard(self.candidate, self.record, {})[1]["guard"]["applied"])

    def test_cache_idempotence_and_minimum_change_rechecks_original_proposal(self):
        self.record["result_times"] = {"start_sec": 3.2, "end_sec": 3.5}
        first, log = apply_boundary_guard(self.candidate, self.record, {})
        self.assertEqual(apply_boundary_guard(self.candidate, log, {}), (first, log))
        result, relaxed = apply_boundary_guard(self.candidate, log, {"merging": {"min_duration_sec": .2}})
        self.assertEqual(result["start_sec"], 3.2)
        self.assertEqual(relaxed["status"], "completed")

    def test_exact_minimum_and_original_short_candidate_are_not_arbitrarily_extended(self):
        self.record["result_times"] = {"start_sec": 3., "end_sec": 3.5}
        self.assertFalse(apply_boundary_guard(self.candidate, self.record, {})[1]["guard"]["applied"])
        self.candidate["end_sec"] = 2.7
        self.record["result_times"] = {"start_sec": 2.5, "end_sec": 2.8}
        self.assertFalse(apply_boundary_guard(self.candidate, self.record, {})[1]["guard"]["applied"])

    def test_normal_and_existing_crossed_fallback_preserve_result_and_status(self):
        result, log = apply_boundary_guard(self.candidate, self.record, {})
        self.assertEqual(result["start_sec"], 2.4)
        self.assertFalse(log["guard"]["applied"])
        self.record.update(status="fallback_crossed_boundaries", result_times={k: self.candidate[k] for k in ("start_sec", "end_sec")})
        self.assertEqual(apply_boundary_guard(self.candidate, self.record, {})[1]["status"], "fallback_crossed_boundaries")


if __name__ == "__main__":
    unittest.main()
