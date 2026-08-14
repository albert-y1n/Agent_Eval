from __future__ import annotations

import json
import os
import subprocess
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

_SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")


def _safe_env_names(env: dict[str, str]) -> list[str]:
    return sorted(key for key in env if any(marker in key.upper() for marker in _SECRET_MARKERS))


@dataclass(frozen=True)
class CommandResult:
    argv: list[str]
    cwd: str
    returncode: int
    duration_seconds: float
    stdout_path: str
    stderr_path: str


def run_command(
    argv: Iterable[str],
    *,
    cwd: Path,
    env: dict[str, str] | None,
    log_dir: Path,
    label: str,
    timeout_seconds: int | None = None,
    stdin_path: Path | None = None,
) -> CommandResult:
    command = [str(item) for item in argv]
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = log_dir / f"{label}.stdout.log"
    stderr_path = log_dir / f"{label}.stderr.log"
    metadata_path = log_dir / f"{label}.command.json"
    process_env = dict(os.environ)
    if env:
        process_env.update(env)
    started_at = datetime.now(UTC).isoformat()
    started = time.monotonic()
    stdin_handle = stdin_path.open("r", encoding="utf-8") if stdin_path else None
    with (
        stdout_path.open("w", encoding="utf-8") as stdout,
        stderr_path.open("w", encoding="utf-8") as stderr,
    ):
        try:
            result = subprocess.run(
                command,
                cwd=cwd,
                env=process_env,
                stdin=stdin_handle,
                stdout=stdout,
                stderr=stderr,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            returncode = result.returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            returncode = 124
            timed_out = True
        finally:
            if stdin_handle is not None:
                stdin_handle.close()
    duration = time.monotonic() - started
    metadata = {
        "argv": command,
        "cwd": str(cwd),
        "started_at": started_at,
        "finished_at": datetime.now(UTC).isoformat(),
        "duration_seconds": duration,
        "returncode": returncode,
        "timed_out": timed_out,
        "secret_env_names_present": _safe_env_names(process_env),
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "stdin_path": str(stdin_path) if stdin_path else None,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return CommandResult(
        argv=command,
        cwd=str(cwd),
        returncode=returncode,
        duration_seconds=duration,
        stdout_path=str(stdout_path),
        stderr_path=str(stderr_path),
    )
