from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .config import ModelSpec


def claude_code_env(model: ModelSpec) -> dict[str, str]:
    api_key = os.environ.get(model.api_key_env, "")
    return {
        "ANTHROPIC_BASE_URL": model.anthropic_base_url,
        "ANTHROPIC_AUTH_TOKEN": api_key,
        "ANTHROPIC_API_KEY": api_key,
        "ANTHROPIC_MODEL": model.name,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": model.name,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": model.name,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": model.name,
        "CLAUDE_CODE_SUBAGENT_MODEL": model.name,
        "CLAUDE_CODE_EFFORT_LEVEL": "max",
        "CLAUDE_CODE_AUTO_COMPACT_WINDOW": "786432",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_ENABLE_TELEMETRY": "0",
        "DISABLE_AUTOUPDATER": "1",
        "DISABLE_TELEMETRY": "1",
        "DISABLE_UPDATES": "1",
    }


def write_claude_env_audit(model: ModelSpec, path: Path) -> None:
    env = claude_code_env(model)
    redacted = {
        key: ("<redacted>" if key in {"ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY"} else value)
        for key, value in env.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(redacted, indent=2, sort_keys=True) + "\n")


def anthropic_effort_probe(model: ModelSpec, output_path: Path) -> dict[str, Any]:
    """Exercise DeepSeek's native Anthropic endpoint with explicit max effort.

    The saved request is authoritative evidence for the preflight path. Benchmark
    trajectories still retain their harness-native records separately.
    """

    api_key = os.environ.get(model.api_key_env, "")
    payload = {
        "model": model.name,
        "max_tokens": 128,
        "messages": [{"role": "user", "content": "Reply with exactly: effort-probe-ok"}],
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "max"},
        "stream": False,
        "metadata": {"user_id": "agent-eval-effort-probe"},
    }
    endpoint = model.anthropic_base_url.rstrip("/") + "/v1/messages"
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode(),
        headers={
            "content-type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    record: dict[str, Any] = {
        "endpoint": endpoint,
        "request": payload,
        "reasoning_effort_assertion": payload["output_config"]["effort"] == "max",
    }
    try:
        with urllib.request.urlopen(
            request, timeout=min(model.request_timeout_seconds, 180)
        ) as response:
            body = json.loads(response.read().decode())
            record.update({"ok": True, "status": response.status, "response": body})
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        record.update({"ok": False, "status": exc.code, "error": body})
    except Exception as exc:  # noqa: BLE001 - persisted as doctor evidence
        record.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    return record


def openai_effort_probe(model: ModelSpec, output_path: Path) -> dict[str, Any]:
    """Exercise the same Chat Completions transport used by AutomationBench."""

    api_key = os.environ.get(model.api_key_env, "")
    payload = {
        "model": model.name,
        "messages": [{"role": "user", "content": "Reply with exactly: effort-probe-ok"}],
        "reasoning_effort": "max",
        "max_tokens": 128,
        "stream": False,
    }
    endpoint = model.openai_base_url.rstrip("/") + "/chat/completions"
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode(),
        headers={
            "content-type": "application/json",
            "authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    record: dict[str, Any] = {
        "endpoint": endpoint,
        "request": payload,
        "reasoning_effort_assertion": payload["reasoning_effort"] == "max",
    }
    try:
        with urllib.request.urlopen(
            request, timeout=min(model.request_timeout_seconds, 180)
        ) as response:
            body = json.loads(response.read().decode())
            record.update({"ok": True, "status": response.status, "response": body})
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        record.update({"ok": False, "status": exc.code, "error": body})
    except Exception as exc:  # noqa: BLE001 - persisted as doctor evidence
        record.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    return record
