from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schema import TrajectoryDocument


def _json_string(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def to_sft_row(document: TrajectoryDocument) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    pending_reasoning: list[str] = []
    for event in document.events:
        if event.type == "reasoning" and isinstance(event.content, str):
            pending_reasoning.append(event.content)
            continue
        if event.type in {"system", "user"}:
            messages.append({"role": event.type, "content": event.content})
            continue
        if event.type == "assistant":
            message: dict[str, Any] = {"role": "assistant", "content": event.content or ""}
            if pending_reasoning:
                message["reasoning_content"] = "\n".join(pending_reasoning)
                pending_reasoning.clear()
            messages.append(message)
            continue
        if event.type == "tool_call":
            if not messages or messages[-1].get("role") != "assistant":
                messages.append({"role": "assistant", "content": ""})
            if pending_reasoning and "reasoning_content" not in messages[-1]:
                messages[-1]["reasoning_content"] = "\n".join(pending_reasoning)
                pending_reasoning.clear()
            messages[-1].setdefault("tool_calls", []).append(
                {
                    "id": event.call_id,
                    "type": "function",
                    "function": {
                        "name": event.tool_name,
                        "arguments": _json_string(event.content),
                    },
                }
            )
            continue
        if event.type == "tool_result":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": event.call_id,
                    "name": event.tool_name,
                    "content": _json_string(event.content),
                }
            )
    return {
        "id": document.trajectory_id,
        "messages": messages,
        "metadata": {
            "run_id": document.run_id,
            "benchmark": document.benchmark,
            "task_id": document.task_id,
            "model": document.model,
            "harness_family": document.harness_family,
            "harness_implementation": document.harness_implementation,
            "reasoning_effort": document.reasoning_effort,
            "score": document.score,
            "status": document.status,
            **document.metadata,
        },
    }


def write_sft(document: TrajectoryDocument, directory: Path) -> Path:
    if not document.training_allowed:
        raise ValueError(
            f"trajectory {document.trajectory_id} is not licensed/authorized for SFT export"
        )
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{document.task_id}.json"
    path.write_text(json.dumps(to_sft_row(document), ensure_ascii=False, indent=2) + "\n")
    return path
