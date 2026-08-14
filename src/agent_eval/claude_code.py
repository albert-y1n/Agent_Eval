from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .process import run_command

DEFAULT_VERSION = "2.1.187"
MCP_ONLY_DENIED_TOOLS = [
    "Bash",
    "CronCreate",
    "CronDelete",
    "CronList",
    "Edit",
    "EnterWorktree",
    "ExitWorktree",
    "Glob",
    "Grep",
    "NotebookEdit",
    "Read",
    "ScheduleWakeup",
    "SendMessage",
    "Skill",
    "Task",
    "TaskCreate",
    "TaskGet",
    "TaskList",
    "TaskOutput",
    "TaskStop",
    "TaskUpdate",
    "WebFetch",
    "Workflow",
    "Write",
]


def claude_settings(
    *,
    deny_local_tools: bool = False,
    allow_web_search: bool = False,
) -> dict[str, Any]:
    denied = ["AskUserQuestion"]
    if not allow_web_search:
        denied.append("WebSearch")
    if deny_local_tools:
        denied.extend(MCP_ONLY_DENIED_TOOLS)
    return {
        "includeCoAuthoredBy": False,
        "cleanupPeriodDays": 3650,
        "skipDangerousModePermissionPrompt": True,
        "hasCompletedOnboarding": True,
        "permissions": {
            "defaultMode": "bypassPermissions",
            "deny": denied,
        },
    }


def write_claude_config(
    directory: Path,
    *,
    deny_local_tools: bool = False,
    allow_web_search: bool = False,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "settings.json"
    path.write_text(
        json.dumps(
            claude_settings(
                deny_local_tools=deny_local_tools,
                allow_web_search=allow_web_search,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def ensure_host_cli(
    cache_root: Path,
    log_dir: Path,
    *,
    version: str = DEFAULT_VERSION,
) -> Path:
    prefix = cache_root / "claude-code" / version
    binary = prefix / "node_modules" / ".bin" / "claude"
    if binary.exists():
        return binary
    prefix.mkdir(parents=True, exist_ok=True)
    result = run_command(
        [
            "npm",
            "install",
            "--prefix",
            str(prefix),
            f"@anthropic-ai/claude-code@{version}",
        ],
        cwd=prefix,
        env=None,
        log_dir=log_dir,
        label="claude-code-install",
        timeout_seconds=1800,
    )
    if result.returncode != 0 or not binary.exists():
        raise RuntimeError("failed to install pinned Claude Code CLI")
    return binary
