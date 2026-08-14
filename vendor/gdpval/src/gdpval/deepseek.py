from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .config import ModelConfig
from .trajectory import TrajectoryWriter


RETRYABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504}


@dataclass(frozen=True)
class APIResult:
    response: dict[str, Any]
    status_code: int
    headers: dict[str, str]
    duration_seconds: float
    attempt: int


def _command_tool(name: str, description: str) -> dict[str, Any]:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Bash command to execute.",
                },
                "timeout_seconds": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 180,
                    "description": "Per-command timeout, capped at the public adapter's 180 seconds.",
                },
                "working_directory": {
                    "type": "string",
                    "description": "Directory under /workspace; defaults to /workspace.",
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
        "strict": False,
    }


def shell_tool() -> dict[str, Any]:
    return _command_tool(
        "shell",
        "Run a shell command inside the isolated grading workspace.",
    )


def bash_tool() -> dict[str, Any]:
    return _command_tool(
        "bash",
        "Run a Bash command in the GDPval sandbox. Reference files are in "
        "/workspace/reference_files and final artifacts must be written under "
        "/workspace/deliverable_files.",
    )


def python_tool() -> dict[str, Any]:
    return {
        "type": "function",
        "name": "python",
        "description": (
            "Execute Python code in the GDPval sandbox. Use installed document, data, media, "
            "scientific, and visualization packages."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python source code to execute."},
                "timeout_seconds": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 180,
                    "description": "Per-call timeout, capped at the public adapter's 180 seconds.",
                },
                "working_directory": {
                    "type": "string",
                    "description": "Directory under /workspace; defaults to /workspace.",
                },
            },
            "required": ["code"],
            "additionalProperties": False,
        },
        "strict": False,
    }


def submit_grade_tool() -> dict[str, Any]:
    return {
        "type": "function",
        "name": "submit_grade",
        "description": "Submit the final GDPval pairwise verdict after inspecting both deliverables.",
        "parameters": {
            "type": "object",
            "properties": {
                "winner": {
                    "type": "string",
                    "enum": ["A", "B", "tie"],
                    "description": "Higher rubric-point total, or tie if totals are equal.",
                },
                "total_a": {"type": "number"},
                "total_b": {"type": "number"},
                "confidence": {"type": "integer", "minimum": 0, "maximum": 100},
                "rationale": {
                    "type": "string",
                    "description": "Concise evidence-based justification for the verdict.",
                },
                "rubric_results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "rubric_item_id": {"type": "string"},
                            "criterion": {"type": "string"},
                            "score_value": {"type": "number"},
                            "a_satisfied": {"type": "boolean"},
                            "b_satisfied": {"type": "boolean"},
                            "a_points": {"type": "number"},
                            "b_points": {"type": "number"},
                            "a_evidence": {"type": "string"},
                            "b_evidence": {"type": "string"},
                        },
                        "required": [
                            "rubric_item_id",
                            "criterion",
                            "score_value",
                            "a_satisfied",
                            "b_satisfied",
                            "a_points",
                            "b_points",
                            "a_evidence",
                            "b_evidence"
                        ],
                        "additionalProperties": False,
                    },
                },
            },
            "required": [
                "winner",
                "total_a",
                "total_b",
                "confidence",
                "rationale",
                "rubric_results"
            ],
            "additionalProperties": False,
        },
        "strict": False,
    }


def output_text(response: dict[str, Any]) -> str:
    direct = response.get("output_text")
    if isinstance(direct, str):
        return direct
    chunks: list[str] = []
    for item in response.get("output") or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for content in item.get("content") or []:
            if isinstance(content, dict) and content.get("type") == "output_text":
                text = content.get("text")
                if isinstance(text, str):
                    chunks.append(text)
    return "".join(chunks)


def function_calls(response: dict[str, Any]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for item in response.get("output") or []:
        if isinstance(item, dict) and item.get("type") in {"function_call", "custom_tool_call"}:
            calls.append(item)
    return calls


def parse_arguments(call: dict[str, Any]) -> dict[str, Any]:
    value = call.get("arguments", call.get("input", {}))
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        raise ValueError(f"tool arguments are neither JSON text nor an object: {type(value)}")
    decoded = json.loads(value)
    if not isinstance(decoded, dict):
        raise ValueError("tool arguments must decode to an object")
    return decoded


def safe_response_headers(headers: httpx.Headers) -> dict[str, str]:
    allowed = {
        "content-type",
        "date",
        "server",
        "x-request-id",
        "request-id",
        "x-ratelimit-limit-requests",
        "x-ratelimit-remaining-requests",
        "x-ratelimit-reset-requests",
        "x-ratelimit-limit-tokens",
        "x-ratelimit-remaining-tokens",
        "x-ratelimit-reset-tokens",
    }
    return {key.lower(): value for key, value in headers.items() if key.lower() in allowed}


class DeepSeekResponsesClient:
    def __init__(self, config: ModelConfig, api_key: str) -> None:
        self.config = config
        self.endpoint = config.base_url.rstrip("/") + "/responses"
        self.models_endpoint = config.base_url.rstrip("/") + "/models"
        self.client = httpx.Client(
            timeout=httpx.Timeout(config.request_timeout_seconds, connect=30.0),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "gdpval-deepseek-reproduction/0.1.0",
            },
        )

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> DeepSeekResponsesClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def list_models(self) -> dict[str, Any]:
        response = self.client.get(self.models_endpoint)
        response.raise_for_status()
        value = response.json()
        if not isinstance(value, dict):
            raise RuntimeError("DeepSeek /models did not return an object")
        return value

    def create_response(
        self,
        *,
        input_items: list[dict[str, Any]],
        instructions: str | None,
        tools: list[dict[str, Any]],
        reasoning_effort: str,
        user: str,
        trajectory: TrajectoryWriter,
        turn: int,
        tool_choice: str | dict[str, Any] = "auto",
    ) -> APIResult:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "input": input_items,
            "tools": tools,
            "tool_choice": tool_choice,
            "reasoning": {"effort": reasoning_effort},
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "max_output_tokens": self.config.max_output_tokens,
            "parallel_tool_calls": True,
            "user": user,
            "store": False,
        }
        if instructions:
            payload["instructions"] = instructions
        request_artifact = trajectory.save_json_artifact(f"turn-{turn:04d}.request.json", payload)
        trajectory.append(
            "model_request",
            turn=turn,
            endpoint=self.endpoint,
            payload=payload,
            artifact=request_artifact,
        )

        last_error: BaseException | None = None
        for attempt in range(1, self.config.max_retries + 1):
            started = time.monotonic()
            try:
                response = self.client.post(self.endpoint, json=payload)
                duration = time.monotonic() - started
                headers = safe_response_headers(response.headers)
                body_text = response.text
                try:
                    body = response.json()
                except json.JSONDecodeError:
                    body = {"non_json_body": body_text}
                if response.status_code in RETRYABLE_STATUS_CODES:
                    last_error = RuntimeError(
                        f"retryable HTTP {response.status_code}: {body_text[:1000]}"
                    )
                    trajectory.append(
                        "model_retry",
                        turn=turn,
                        attempt=attempt,
                        status_code=response.status_code,
                        duration_seconds=duration,
                        headers=headers,
                        error=str(last_error),
                    )
                    self._sleep(attempt, response.headers.get("retry-after"))
                    continue
                if response.status_code >= 400:
                    trajectory.append(
                        "model_error",
                        turn=turn,
                        attempt=attempt,
                        status_code=response.status_code,
                        duration_seconds=duration,
                        headers=headers,
                        body=body,
                    )
                    raise RuntimeError(
                        f"DeepSeek Responses API HTTP {response.status_code}: {body_text[:2000]}"
                    )
                if not isinstance(body, dict):
                    raise RuntimeError("DeepSeek Responses API returned non-object JSON")
                response_artifact = trajectory.save_json_artifact(
                    f"turn-{turn:04d}.response.json", body
                )
                trajectory.append(
                    "model_response",
                    turn=turn,
                    attempt=attempt,
                    status_code=response.status_code,
                    duration_seconds=duration,
                    headers=headers,
                    response=body,
                    artifact=response_artifact,
                )
                return APIResult(body, response.status_code, headers, duration, attempt)
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_error = exc
                trajectory.append(
                    "model_retry",
                    turn=turn,
                    attempt=attempt,
                    status_code=None,
                    duration_seconds=time.monotonic() - started,
                    error=f"{type(exc).__name__}: {exc}",
                )
                self._sleep(attempt, None)
        raise RuntimeError(
            f"DeepSeek request failed after {self.config.max_retries} attempts: {last_error}"
        )

    @staticmethod
    def _sleep(attempt: int, retry_after: str | None) -> None:
        if retry_after:
            try:
                delay = min(float(retry_after), 60.0)
            except ValueError:
                delay = 0.0
            if delay > 0:
                time.sleep(delay)
                return
        ceiling = min(2 ** (attempt - 1), 60)
        time.sleep(random.uniform(0.5, max(0.5, float(ceiling))))
