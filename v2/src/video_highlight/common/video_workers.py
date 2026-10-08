"""有界视频级线程池；工作线程不写批次级 manifest。"""

from __future__ import annotations

import traceback
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from typing import Any, Callable, Sequence

from video_highlight.common.manifest import failure_record


VideoTask = Callable[[str], dict[str, Any]]
PersistCallback = Callable[[list[dict[str, Any]], list[dict[str, Any]]], None]


def run_video_tasks(
    video_ids: Sequence[str],
    *,
    max_workers: int,
    task: VideoTask,
    strict: bool,
    persist: PersistCallback,
    logger: Any = None,
    stage_label: str = "stage",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """并发处理隔离视频，并按输入顺序返回、持久化结果。

    task 可以在工作线程中写当前视频自己的目录；批次级 manifest 必须通过
    persist 在调度线程中写入，避免多个线程同时覆盖同一 JSONL。严格模式
    发生首个失败后会取消尚未开始的任务，已运行任务仍会安全收尾。
    """

    ordered_ids = [str(video_id) for video_id in video_ids]
    if not ordered_ids:
        return [], []
    worker_count = int(max_workers)
    if worker_count < 1:
        raise ValueError("max_workers 必须大于等于 1")
    worker_count = min(worker_count, len(ordered_ids))
    position_by_id = {
        video_id: position
        for position, video_id in enumerate(ordered_ids, start=1)
    }
    records_by_id: dict[str, dict[str, Any]] = {}
    failures_by_id: dict[str, dict[str, Any]] = {}
    first_error: BaseException | None = None

    def ordered_records() -> list[dict[str, Any]]:
        return [
            records_by_id[video_id]
            for video_id in ordered_ids
            if video_id in records_by_id
        ]

    def ordered_failures() -> list[dict[str, Any]]:
        return [
            failures_by_id[video_id]
            for video_id in ordered_ids
            if video_id in failures_by_id
        ]

    def execute(video_id: str) -> dict[str, Any]:
        if logger:
            logger.info(
                "[%d/%d] %s 处理 video_id=%s",
                position_by_id[video_id],
                len(ordered_ids),
                stage_label,
                video_id,
            )
        return task(video_id)

    with ThreadPoolExecutor(
        max_workers=worker_count,
        thread_name_prefix=f"{stage_label.lower().replace(' ', '-')}-video",
    ) as executor:
        futures: dict[Future[dict[str, Any]], str] = {
            executor.submit(execute, video_id): video_id
            for video_id in ordered_ids
        }
        for future in as_completed(futures):
            video_id = futures[future]
            if future.cancelled():
                continue
            try:
                record = future.result()
            except Exception as error:
                record = failure_record(video_id, error)
                record["traceback"] = traceback.format_exc()
                failures_by_id[video_id] = record
                if logger:
                    logger.exception("%s video_id=%s 处理失败", stage_label, video_id)
                if strict and first_error is None:
                    first_error = error
                    for pending in futures:
                        if pending is not future:
                            pending.cancel()
            records_by_id[video_id] = record
            persist(ordered_records(), ordered_failures())

    if first_error is not None:
        raise first_error
    return ordered_records(), ordered_failures()
