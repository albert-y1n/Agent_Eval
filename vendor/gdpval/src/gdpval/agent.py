from __future__ import annotations

import json
import shlex
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Config
from .deepseek import (
    DeepSeekResponsesClient,
    bash_tool,
    function_calls,
    output_text,
    parse_arguments,
    python_tool,
    shell_tool,
    submit_grade_tool,
)
from .prompts import JUDGE_SYSTEM_PROMPT
from .sandbox import DockerSandbox
from .trajectory import TrajectoryWriter, atomic_write_json, sha256_file, utc_now


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cached_input_tokens: int = 0
    calls: int = 0
    raw: list[dict[str, Any]] = field(default_factory=list)

    def add(self, response: dict[str, Any]) -> None:
        value = response.get("usage")
        if not isinstance(value, dict):
            return
        self.calls += 1
        self.raw.append(value)
        self.input_tokens += _integer(value, "input_tokens")
        self.output_tokens += _integer(value, "output_tokens")
        input_details = value.get("input_tokens_details") or {}
        output_details = value.get("output_tokens_details") or {}
        if isinstance(input_details, dict):
            self.cached_input_tokens += _integer(input_details, "cached_tokens")
        if isinstance(output_details, dict):
            self.reasoning_tokens += _integer(output_details, "reasoning_tokens")

    def as_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "raw": self.raw,
        }


def _integer(value: dict[str, Any], key: str) -> int:
    item = value.get(key, 0)
    return int(item) if isinstance(item, (int, float)) else 0


def _input_message(prompt: str) -> dict[str, Any]:
    return {"role": "user", "content": [{"type": "input_text", "text": prompt}]}


def _response_output_items(response: dict[str, Any]) -> list[dict[str, Any]]:
    items = response.get("output") or []
    return [item for item in items if isinstance(item, dict)]


def _call_id(call: dict[str, Any]) -> str:
    value = call.get("call_id") or call.get("id")
    if not isinstance(value, str) or not value:
        raise ValueError("tool call has no call_id")
    return value


def _tool_output_item(call_id: str, value: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function_call_output",
        "call_id": call_id,
        "output": json.dumps(value, ensure_ascii=False),
    }


def _truncate_for_model(value: str, limit: int) -> tuple[str, bool]:
    if len(value) <= limit:
        return value, False
    head = limit * 2 // 3
    tail = limit - head
    return (
        value[:head]
        + f"\n\n...[{len(value) - limit} characters omitted from model context; full output is saved in the trajectory]...\n\n"
        + value[-tail:],
        True,
    )


def _execute_shell_call(
    call: dict[str, Any],
    sandbox: DockerSandbox,
    config: Config,
) -> dict[str, Any]:
    try:
        arguments = parse_arguments(call)
        command = arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            raise ValueError("shell.command must be a non-empty string")
        working_directory = arguments.get("working_directory", "/workspace")
        if not isinstance(working_directory, str):
            raise ValueError("shell.working_directory must be a string")
        requested_timeout = arguments.get("timeout_seconds")
        timeout = int(requested_timeout) if requested_timeout is not None else None
        result = sandbox.shell(
            command,
            timeout_seconds=timeout,
            working_directory=working_directory,
            tool_name=str(call.get("name") or "shell"),
            model_call_id=_call_id(call),
        )
        stdout, stdout_truncated = _truncate_for_model(
            result.stdout, config.agent.max_tool_output_chars
        )
        stderr, stderr_truncated = _truncate_for_model(
            result.stderr, config.agent.max_tool_output_chars
        )
        return {
            "exit_code": result.exit_code,
            "timed_out": result.timed_out,
            "duration_seconds": round(result.duration_seconds, 6),
            "stdout": stdout,
            "stderr": stderr,
            "stdout_truncated_for_model": stdout_truncated,
            "stderr_truncated_for_model": stderr_truncated,
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _execute_python_call(
    call: dict[str, Any],
    sandbox: DockerSandbox,
    config: Config,
) -> dict[str, Any]:
    try:
        arguments = parse_arguments(call)
        code = arguments.get("code")
        if not isinstance(code, str) or not code.strip():
            raise ValueError("python.code must be a non-empty string")
        working_directory = arguments.get("working_directory", "/workspace")
        if not isinstance(working_directory, str):
            raise ValueError("python.working_directory must be a string")
        requested_timeout = arguments.get("timeout_seconds")
        timeout = int(requested_timeout) if requested_timeout is not None else None
        result = sandbox.shell(
            f"python -c {shlex.quote(code)}",
            timeout_seconds=timeout,
            working_directory=working_directory,
            tool_name="python",
            model_call_id=_call_id(call),
        )
        stdout, stdout_truncated = _truncate_for_model(
            result.stdout, config.agent.max_tool_output_chars
        )
        stderr, stderr_truncated = _truncate_for_model(
            result.stderr, config.agent.max_tool_output_chars
        )
        return {
            "exit_code": result.exit_code,
            "timed_out": result.timed_out,
            "duration_seconds": round(result.duration_seconds, 6),
            "stdout": stdout,
            "stderr": stderr,
            "stdout_truncated_for_model": stdout_truncated,
            "stderr_truncated_for_model": stderr_truncated,
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def collect_deliverable_manifest(deliverable_dir: Path) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    if not deliverable_dir.exists():
        return manifest
    for path in sorted(deliverable_dir.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"deliverable symlinks are not allowed: {path}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"unsupported deliverable file type: {path}")
        manifest.append(
            {
                "path": path.relative_to(deliverable_dir).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return manifest


@dataclass(frozen=True)
class AgentResult:
    final_text: str
    turns: int
    usage: dict[str, Any]
    model_versions: tuple[str, ...]
    deliverables: tuple[dict[str, Any], ...]
    completed_at: str


def run_generation_agent(
    *,
    prompt: str,
    user_id: str,
    client: DeepSeekResponsesClient,
    sandbox: DockerSandbox,
    trajectory: TrajectoryWriter,
    config: Config,
    deliverable_dir: Path,
) -> AgentResult:
    input_items = [_input_message(prompt)]
    tools: list[dict[str, Any]] = [bash_tool(), python_tool()]
    if config.agent.enable_web_search:
        tools.append({"type": "web_search"})
    usage = Usage()
    versions: set[str] = set()
    started = time.monotonic()

    for turn in range(1, config.agent.max_turns + 1):
        if time.monotonic() - started > config.agent.task_timeout_seconds:
            raise TimeoutError(
                f"task exceeded {config.agent.task_timeout_seconds} seconds before turn {turn}"
            )
        result = client.create_response(
            input_items=input_items,
            instructions=None,
            tools=tools,
            reasoning_effort=config.model.reasoning_effort,
            user=user_id,
            trajectory=trajectory,
            turn=turn,
        )
        response = result.response
        usage.add(response)
        model = response.get("model")
        if isinstance(model, str):
            versions.add(model)
        calls = function_calls(response)
        if not calls:
            final_text = output_text(response)
            if not final_text and response.get("status") != "completed":
                raise RuntimeError(
                    f"model stopped without final text; response status={response.get('status')!r}"
                )
            deliverables = collect_deliverable_manifest(deliverable_dir)
            completed_at = utc_now()
            trajectory.append(
                "agent_complete",
                turn=turn,
                final_text=final_text,
                usage=usage.as_dict(),
                model_versions=sorted(versions),
                deliverables=deliverables,
            )
            (trajectory.task_dir / "final.txt").write_text(final_text, encoding="utf-8")
            atomic_write_json(trajectory.task_dir / "deliverable_manifest.json", deliverables)
            return AgentResult(
                final_text=final_text,
                turns=turn,
                usage=usage.as_dict(),
                model_versions=tuple(sorted(versions)),
                deliverables=tuple(deliverables),
                completed_at=completed_at,
            )

        input_items.extend(_response_output_items(response))
        for call in calls:
            name = call.get("name")
            call_id = _call_id(call)
            if name == "bash":
                tool_result = _execute_shell_call(call, sandbox, config)
            elif name == "python":
                tool_result = _execute_python_call(call, sandbox, config)
            else:
                tool_result = {"error": f"unsupported function tool: {name!r}"}
            input_items.append(_tool_output_item(call_id, tool_result))

    raise RuntimeError(f"agent reached max_turns={config.agent.max_turns} without a final answer")


@dataclass(frozen=True)
class JudgeResult:
    grade: dict[str, Any]
    turns: int
    usage: dict[str, Any]
    model_versions: tuple[str, ...]
    completed_at: str


def _validate_grade(
    value: dict[str, Any], rubric_items: list[dict[str, Any]]
) -> dict[str, Any]:
    confidence = value.get("confidence")
    if not isinstance(confidence, int) or not 0 <= confidence <= 100:
        raise ValueError("submit_grade.confidence must be an integer from 0 to 100")
    rationale = value.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("submit_grade.rationale must be non-empty")
    rubric_results = value.get("rubric_results")
    if not isinstance(rubric_results, list):
        raise ValueError("submit_grade.rubric_results must be a list")
    expected: dict[str, dict[str, Any]] = {}
    for item in rubric_items:
        item_id = item.get("rubric_item_id")
        score = item.get("score")
        if not isinstance(item_id, str) or not isinstance(score, (int, float)):
            raise ValueError("rubric item is missing rubric_item_id or numeric score")
        if item_id in expected:
            raise ValueError(f"rubric contains duplicate rubric_item_id: {item_id}")
        criterion = item.get("criterion")
        if not isinstance(criterion, str) or not criterion.strip():
            raise ValueError(f"rubric item {item_id} has no criterion")
        expected[item_id] = item
    actual: dict[str, dict[str, Any]] = {}
    for result in rubric_results:
        if not isinstance(result, dict):
            raise ValueError("each rubric result must be an object")
        item_id = result.get("rubric_item_id")
        if not isinstance(item_id, str) or item_id not in expected:
            raise ValueError(f"unknown rubric_item_id: {item_id!r}")
        if item_id in actual:
            raise ValueError(f"duplicate rubric_item_id: {item_id}")
        item = expected[item_id]
        if result.get("criterion") != item["criterion"]:
            raise ValueError(f"criterion mismatch for rubric item {item_id}")
        score = float(item["score"])
        if float(result.get("score_value")) != score:
            raise ValueError(f"score_value mismatch for rubric item {item_id}")
        for side in ("a", "b"):
            satisfied = result.get(f"{side}_satisfied")
            points = result.get(f"{side}_points")
            evidence = result.get(f"{side}_evidence")
            if not isinstance(satisfied, bool):
                raise ValueError(f"{side}_satisfied must be boolean for rubric item {item_id}")
            if not isinstance(points, (int, float)):
                raise ValueError(f"{side}_points must be numeric for rubric item {item_id}")
            expected_points = score if satisfied else 0.0
            if abs(float(points) - expected_points) > 1e-9:
                raise ValueError(f"{side}_points mismatch for rubric item {item_id}")
            if not isinstance(evidence, str) or not evidence.strip():
                raise ValueError(f"{side}_evidence must be non-empty for rubric item {item_id}")
        actual[item_id] = result
    missing = sorted(set(expected) - set(actual))
    if missing:
        raise ValueError(f"submit_grade omitted {len(missing)} rubric items")
    total_a = sum(float(result["a_points"]) for result in actual.values())
    total_b = sum(float(result["b_points"]) for result in actual.values())
    if not isinstance(value.get("total_a"), (int, float)) or abs(
        float(value["total_a"]) - total_a
    ) > 1e-9:
        raise ValueError("submit_grade.total_a does not equal rubric item sum")
    if not isinstance(value.get("total_b"), (int, float)) or abs(
        float(value["total_b"]) - total_b
    ) > 1e-9:
        raise ValueError("submit_grade.total_b does not equal rubric item sum")
    expected_winner = "A" if total_a > total_b else "B" if total_b > total_a else "tie"
    if value.get("winner") != expected_winner:
        raise ValueError(
            f"submit_grade.winner must be {expected_winner} from rubric totals, "
            f"not {value.get('winner')!r}"
        )
    return {**value, "total_a": total_a, "total_b": total_b}


def run_judge_agent(
    *,
    prompt: str,
    user_id: str,
    client: DeepSeekResponsesClient,
    sandbox: DockerSandbox,
    trajectory: TrajectoryWriter,
    config: Config,
    rubric_items: list[dict[str, Any]],
) -> JudgeResult:
    input_items = [_input_message(prompt)]
    tools: list[dict[str, Any]] = [shell_tool(), submit_grade_tool()]
    if config.grading.enable_web_search:
        tools.append({"type": "web_search"})
    usage = Usage()
    versions: set[str] = set()
    started = time.monotonic()

    for turn in range(1, config.grading.max_turns + 1):
        if time.monotonic() - started > config.grading.task_timeout_seconds:
            raise TimeoutError(
                f"judge exceeded {config.grading.task_timeout_seconds} seconds before turn {turn}"
            )
        result = client.create_response(
            input_items=input_items,
            instructions=JUDGE_SYSTEM_PROMPT,
            tools=tools,
            reasoning_effort=config.grading.reasoning_effort,
            user=user_id,
            trajectory=trajectory,
            turn=turn,
        )
        response = result.response
        usage.add(response)
        model = response.get("model")
        if isinstance(model, str):
            versions.add(model)
        calls = function_calls(response)
        submit_calls = [call for call in calls if call.get("name") == "submit_grade"]
        other_calls = [call for call in calls if call.get("name") != "submit_grade"]

        if submit_calls and not other_calls and len(submit_calls) == 1:
            try:
                grade = _validate_grade(parse_arguments(submit_calls[0]), rubric_items)
            except Exception as exc:
                input_items.extend(_response_output_items(response))
                input_items.append(
                    _tool_output_item(
                        _call_id(submit_calls[0]),
                        {
                            "error": (
                                f"Invalid rubric submission: {type(exc).__name__}: {exc}. "
                                "Correct the complete rubric result and call submit_grade again."
                            )
                        },
                    )
                )
                continue
            completed_at = utc_now()
            trajectory.append(
                "judge_complete",
                turn=turn,
                grade=grade,
                usage=usage.as_dict(),
                model_versions=sorted(versions),
            )
            atomic_write_json(trajectory.task_dir / "grade.json", grade)
            return JudgeResult(
                grade=grade,
                turns=turn,
                usage=usage.as_dict(),
                model_versions=tuple(sorted(versions)),
                completed_at=completed_at,
            )

        if not calls:
            # A final-text answer is not a grade. Keep the text in context and insist on the tool.
            input_items.extend(_response_output_items(response))
            input_items.append(
                _input_message("You must inspect as needed and call submit_grade; final prose is not accepted.")
            )
            continue

        input_items.extend(_response_output_items(response))
        for call in calls:
            call_id = _call_id(call)
            name = call.get("name")
            if name == "shell":
                tool_result = _execute_shell_call(call, sandbox, config)
            elif name == "submit_grade":
                tool_result = {
                    "error": "submit_grade must be the only function call in its turn; inspect first, then submit"
                }
            else:
                tool_result = {"error": f"unsupported function tool: {name!r}"}
            input_items.append(_tool_output_item(call_id, tool_result))

    raise RuntimeError(f"judge reached max_turns={config.grading.max_turns} without a verdict")
