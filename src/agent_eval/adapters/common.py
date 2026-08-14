from __future__ import annotations

import shutil
from typing import Any

from ..deepseek import anthropic_effort_probe, openai_effort_probe, write_claude_env_audit


def command_checks(commands: list[str]) -> dict[str, str | None]:
    return {command: shutil.which(command) for command in commands}


def basic_doctor(
    adapter: Any,
    *,
    commands: list[str],
    probe_anthropic: bool = False,
    probe_openai: bool = False,
) -> dict[str, Any]:
    checks = command_checks(commands)
    errors = [f"missing command: {name}" for name, path in checks.items() if path is None]
    source_exists = adapter.source_root.is_dir()
    if not source_exists:
        errors.append(f"source directory missing: {adapter.source_root}")
    probe = None
    if probe_anthropic and not errors:
        write_claude_env_audit(adapter.config.model, adapter.paths.raw_dir / "claude-code-env.json")
        probe = anthropic_effort_probe(
            adapter.config.model,
            adapter.paths.raw_dir / "deepseek-anthropic-effort-probe.json",
        )
        if not probe.get("ok") or not probe.get("reasoning_effort_assertion"):
            errors.append("DeepSeek Anthropic max-effort probe failed")
    openai_probe = None
    if probe_openai and not errors:
        openai_probe = openai_effort_probe(
            adapter.config.model,
            adapter.paths.raw_dir / "deepseek-openai-effort-probe.json",
        )
        if not openai_probe.get("ok") or not openai_probe.get("reasoning_effort_assertion"):
            errors.append("DeepSeek Chat Completions max-effort probe failed")
    return {
        "schema": "agent-eval.doctor.v1",
        "benchmark": adapter.name,
        "ok": not errors,
        "commands": checks,
        "source_exists": source_exists,
        "reasoning_effort": adapter.config.model.reasoning_effort,
        "anthropic_probe": probe,
        "openai_probe": openai_probe,
        "errors": errors,
    }
