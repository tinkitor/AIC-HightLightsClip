"""视频级线程池的并发、顺序与失败持久化测试。"""

from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from video_highlight.common.video_workers import run_video_tasks


class VideoWorkerTests(unittest.TestCase):
    def test_tasks_overlap_but_manifest_keeps_input_order(self) -> None:
        gate = threading.Barrier(2)
        lock = threading.Lock()
        active = 0
        maximum_active = 0
        persisted: list[tuple[list[str], list[str]]] = []

        def task(video_id: str) -> dict:
            nonlocal active, maximum_active
            with lock:
                active += 1
                maximum_active = max(maximum_active, active)
            try:
                if video_id in {"0", "1"}:
                    gate.wait(timeout=2.0)
                # 故意让 1 比 0 先结束，验证完成顺序不会污染 manifest 顺序。
                if video_id == "0":
                    time.sleep(0.03)
                return {"video_id": video_id, "status": "success"}
            finally:
                with lock:
                    active -= 1

        def persist(manifest: list[dict], failures: list[dict]) -> None:
            persisted.append((
                [row["video_id"] for row in manifest],
                [row["video_id"] for row in failures],
            ))

        manifest, failures = run_video_tasks(
            ["0", "1", "2"],
            max_workers=2,
            task=task,
            strict=False,
            persist=persist,
        )

        self.assertEqual(maximum_active, 2)
        self.assertEqual([row["video_id"] for row in manifest], ["0", "1", "2"])
        self.assertEqual(failures, [])
        self.assertEqual(persisted[-1], (["0", "1", "2"], []))

    def test_non_strict_failure_is_recorded_and_other_videos_continue(self) -> None:
        def task(video_id: str) -> dict:
            if video_id == "1":
                raise RuntimeError("boom")
            return {"video_id": video_id, "status": "success"}

        manifest, failures = run_video_tasks(
            ["0", "1", "2"],
            max_workers=3,
            task=task,
            strict=False,
            persist=lambda _manifest, _failures: None,
        )

        self.assertEqual([row["video_id"] for row in manifest], ["0", "1", "2"])
        self.assertEqual(manifest[1]["status"], "failed")
        self.assertEqual([row["video_id"] for row in failures], ["1"])
        self.assertIn("RuntimeError", failures[0]["traceback"])


if __name__ == "__main__":
    unittest.main()
