from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from .schema import TrajectoryDocument


def audit_trajectory(document: TrajectoryDocument) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    if [event.seq for event in document.events] != list(range(len(document.events))):
        errors.append("event sequence is not contiguous from zero")
    if document.reasoning_effort != "max":
        errors.append("reasoning_effort is not max")
    assistant_events = [
        event for event in document.events if event.type in {"assistant", "reasoning"}
    ]
    assistant_efforts = {
        event.reasoning_effort for event in assistant_events if event.reasoning_effort is not None
    }
    if assistant_efforts - {"max"}:
        errors.append(
            f"assistant events contain non-max effort values: {sorted(assistant_efforts)}"
        )
    if any(event.reasoning_effort is None for event in assistant_events):
        errors.append("assistant/reasoning events are missing reasoning_effort")
    if not any(event.type == "user" for event in document.events):
        errors.append("trajectory has no user event")
    if not any(event.type == "assistant" for event in document.events):
        errors.append("trajectory has no assistant event")
    missing_artifacts = sorted(
        artifact for artifact in document.raw_artifacts if not Path(artifact).exists()
    )
    if missing_artifacts:
        errors.append(f"raw artifacts do not exist: {missing_artifacts}")
    tool_calls = [event for event in document.events if event.type == "tool_call"]
    tool_results = [event for event in document.events if event.type == "tool_result"]
    if any(not event.call_id for event in tool_calls):
        errors.append("tool calls contain missing call_id values")
    if any(not event.call_id for event in tool_results):
        errors.append("tool results contain missing call_id values")
    call_counts = Counter(event.call_id for event in tool_calls if event.call_id)
    result_counts = Counter(event.call_id for event in tool_results if event.call_id)
    duplicate_calls = sorted(call_id for call_id, count in call_counts.items() if count != 1)
    duplicate_results = sorted(call_id for call_id, count in result_counts.items() if count != 1)
    if duplicate_calls:
        errors.append(f"tool call IDs are not unique: {duplicate_calls}")
    if duplicate_results:
        errors.append(f"tool result IDs are not unique: {duplicate_results}")
    calls = set(call_counts)
    results = set(result_counts)
    missing_results = sorted(calls - results)
    orphan_results = sorted(results - calls)
    if missing_results:
        errors.append(f"tool calls without recorded result: {missing_results}")
    if orphan_results:
        errors.append(f"tool results without recorded call: {orphan_results}")
    calls_by_id = {event.call_id: event for event in tool_calls if event.call_id}
    for result in tool_results:
        call = calls_by_id.get(result.call_id)
        if call and call.tool_name and result.tool_name and call.tool_name != result.tool_name:
            errors.append(
                f"tool name mismatch for {result.call_id}: {call.tool_name!r} != {result.tool_name!r}"
            )
    return {
        "schema": "agent-eval.trajectory-audit.v1",
        "trajectory_id": document.trajectory_id,
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "event_count": len(document.events),
        "tool_call_count": len(tool_calls),
        "tool_result_count": len(tool_results),
        "training_allowed": document.training_allowed,
        "training_restriction": document.training_restriction,
    }


def write_audit(document: TrajectoryDocument, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{document.task_id}.audit.json"
    path.write_text(json.dumps(audit_trajectory(document), indent=2) + "\n")
    return path
