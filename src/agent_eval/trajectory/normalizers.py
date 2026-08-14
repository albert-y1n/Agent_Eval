from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schema import TrajectoryEvent


def events_from_claude_stream(path: Path) -> tuple[list[TrajectoryEvent], dict[str, Any]]:
    events: list[TrajectoryEvent] = []
    metadata: dict[str, Any] = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }
    pending_calls: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        event_type = event.get("type")
        if event_type == "system" and event.get("subtype") == "init":
            metadata.update(
                {
                    key: event.get(key)
                    for key in ("session_id", "claude_code_version", "cwd", "model")
                    if event.get(key) is not None
                }
            )
            metadata["tools"] = event.get("tools") or []
        elif event_type == "assistant":
            message = event.get("message") or {}
            for block in message.get("content") or []:
                if not isinstance(block, dict):
                    continue
                block_type = block.get("type")
                if block_type in {"thinking", "reasoning"}:
                    events.append(
                        TrajectoryEvent(
                            seq=len(events),
                            type="reasoning",
                            role="assistant",
                            content=block.get("thinking") or block.get("text") or "",
                            model=message.get("model"),
                            reasoning_effort="max",
                        )
                    )
                elif block_type == "text":
                    events.append(
                        TrajectoryEvent(
                            seq=len(events),
                            type="assistant",
                            role="assistant",
                            content=block.get("text") or "",
                            model=message.get("model"),
                            reasoning_effort="max",
                        )
                    )
                elif block_type == "tool_use":
                    call_id = str(block.get("id") or f"call-{len(pending_calls)}")
                    tool_name = str(block.get("name") or "")
                    pending_calls[call_id] = tool_name
                    events.append(
                        TrajectoryEvent(
                            seq=len(events),
                            type="tool_call",
                            role="assistant",
                            call_id=call_id,
                            tool_name=tool_name,
                            content=json.dumps(block.get("input") or {}, ensure_ascii=False),
                        )
                    )
        elif event_type == "user":
            message = event.get("message") or {}
            for block in message.get("content") or []:
                if not isinstance(block, dict) or block.get("type") != "tool_result":
                    continue
                call_id = str(block.get("tool_use_id") or "")
                content = block.get("content") or ""
                if isinstance(content, list):
                    content = "".join(
                        str(item.get("text") or "")
                        for item in content
                        if isinstance(item, dict) and item.get("type") == "text"
                    )
                events.append(
                    TrajectoryEvent(
                        seq=len(events),
                        type="tool_result",
                        role="tool",
                        call_id=call_id,
                        tool_name=pending_calls.get(call_id),
                        content=content,
                    )
                )
        elif event_type == "result":
            usage = event.get("usage") or {}
            for key in (
                "input_tokens",
                "output_tokens",
                "cache_read_input_tokens",
                "cache_creation_input_tokens",
            ):
                metadata[key] = int(usage.get(key) or 0)
            metadata.update(
                {
                    key: event.get(key)
                    for key in ("subtype", "is_error", "duration_ms", "num_turns", "session_id")
                    if event.get(key) is not None
                }
            )
    return events, metadata


def events_from_execution_trace(trace: list[dict[str, Any]]) -> list[TrajectoryEvent]:
    events: list[TrajectoryEvent] = []
    for item in trace:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        role = item.get("role")
        if item_type == "text" and role in {"system", "user", "assistant"}:
            events.append(
                TrajectoryEvent(
                    seq=len(events),
                    timestamp=item.get("timestamp"),
                    type=role,
                    role=role,
                    content=item.get("content") or "",
                    model=(item.get("llm") or {}).get("model") if role == "assistant" else None,
                    reasoning_effort="max" if role == "assistant" else None,
                )
            )
        elif item_type == "reasoning":
            events.append(
                TrajectoryEvent(
                    seq=len(events),
                    timestamp=item.get("timestamp"),
                    type="reasoning",
                    role="assistant",
                    content=item.get("content") or "",
                    reasoning_effort="max",
                )
            )
        elif item_type == "tool":
            call_id = item.get("callID") or item.get("call_id")
            tool_name = item.get("tool") or item.get("name")
            events.append(
                TrajectoryEvent(
                    seq=len(events),
                    timestamp=item.get("startedAt") or item.get("timestamp"),
                    type="tool_call",
                    role="assistant",
                    call_id=call_id,
                    tool_name=tool_name,
                    content=json.dumps(item.get("input") or {}, ensure_ascii=False),
                )
            )
            events.append(
                TrajectoryEvent(
                    seq=len(events),
                    timestamp=item.get("finishedAt") or item.get("timestamp"),
                    type="tool_result",
                    role="tool",
                    call_id=call_id,
                    tool_name=tool_name,
                    content=item.get("output"),
                    status=item.get("status"),
                    exit_code=item.get("exitCode"),
                )
            )
    return events
