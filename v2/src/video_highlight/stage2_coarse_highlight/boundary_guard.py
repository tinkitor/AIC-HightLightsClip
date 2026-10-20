"""对已有边界判断应用确定性的失败回退，不调用模型或读取参考答案。"""

from __future__ import annotations

from typing import Any

GUARD_VERSION = "minimum_duration_fallback.v1"
GUARD_POLICY = "minimum_duration_only"


def apply_boundary_guard(candidate: dict[str, Any], record: dict[str, Any],
                         config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """恢复整个粗候选；旧缓存和新响应共用规则，保留细化原始证据。

    分类缓存仍可复用。每次依据原始提议重算保护，避免缓存结果绕过保护，
    也避免修改 merging.min_duration_sec 后沿用旧的保护结论。
    """
    coarse = {k: float(candidate[k]) for k in ("start_sec", "end_sec")}
    proposed = dict(record.get("pre_guard_result_times", record["result_times"]))
    original_status = record.get("pre_guard_status", record.get("status", "completed"))
    minimum = float(config.get("merging", {}).get("min_duration_sec", 0.5))
    moved = any(abs(float(proposed[k]) - coarse[k]) > 1e-9 for k in coarse)
    reasons: list[str] = []
    weak_sides: list[str] = []
    decisions: dict[int, set[bool]] = {}
    if (coarse["end_sec"] - coarse["start_sec"] >= minimum
            and float(proposed["end_sec"]) - float(proposed["start_sec"]) < minimum):
        reasons.append("below_min_duration")
    for side, detail in record.get("boundaries", {}).items():
        if side not in ("start", "end"):
            continue
        indices = detail.get("keep_indices")
        if (detail.get("status") == "refined" and indices is not None
                and len(indices) == 1
                and abs(float(proposed[f"{side}_sec"]) - coarse[f"{side}_sec"]) > 1e-9):
            weak_sides.append(side)
        for sample in detail.get("samples", []):
            kept = sample.get("raw_kept", sample.get("kept"))
            if type(kept) is bool:
                decisions.setdefault(int(sample["frame_id"]), set()).add(kept)
    conflicts = sorted(frame for frame, values in decisions.items() if len(values) > 1)
    # 孤立点和冲突只作为诊断：它们并不充分证明整个细化区间无效。
    warnings = []
    if weak_sides:
        warnings.append("isolated_keep")
    if conflicts and moved:
        warnings.append("conflicting_frame_decisions")
    applied = bool(reasons)
    result_times = coarse if applied else proposed
    updated_record = {**record,
                      "pre_guard_status": original_status,
                      "pre_guard_result_times": proposed,
                      "result_times": dict(result_times),
                      "status": "fallback_guard" if applied else original_status,
                      "guard": {"version": GUARD_VERSION, "applied": applied,
                                "reasons": reasons, "warnings": warnings,
                                "min_duration_sec": minimum,
                                "weak_sides": weak_sides, "conflicting_frames": conflicts}}
    return {**candidate, **result_times}, updated_record
