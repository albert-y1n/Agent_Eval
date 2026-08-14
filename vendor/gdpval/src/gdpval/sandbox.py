from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Config
from .trajectory import TrajectoryWriter, sha256_bytes


@dataclass(frozen=True)
class ShellResult:
    command: str
    working_directory: str
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_seconds: float


def docker_available() -> tuple[bool, str]:
    binary = shutil.which("docker")
    if not binary:
        return False, "docker executable not found"
    result = subprocess.run(
        [binary, "info", "--format", "{{json .ServerVersion}}"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        return False, result.stderr.strip() or result.stdout.strip()
    return True, result.stdout.strip()


def image_exists(image: str) -> bool:
    result = subprocess.run(
        ["docker", "image", "inspect", image],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=30,
        check=False,
    )
    return result.returncode == 0


def image_digest(image: str) -> dict[str, Any]:
    result = subprocess.run(
        [
            "docker",
            "image",
            "inspect",
            image,
            "--format",
            "{{json .Id}} {{json .RepoDigests}}",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    image_id, _, repo_digests = result.stdout.strip().partition(" ")
    return {"id": json.loads(image_id), "repo_digests": json.loads(repo_digests or "[]")}


def build_image(config: Config, project_root: Path, *, pull: bool = False) -> None:
    dockerfile = project_root / config.sandbox.dockerfile
    if not dockerfile.is_file():
        raise FileNotFoundError(dockerfile)
    command = [
        "docker",
        "build",
        "--platform",
        "linux/amd64",
        "--tag",
        config.sandbox.image,
        "--file",
        str(dockerfile),
    ]
    if pull:
        command.append("--pull")
    command.append(str(dockerfile.parent))
    subprocess.run(command, cwd=project_root, check=True)


class DockerSandbox:
    def __init__(
        self,
        config: Config,
        mounts: dict[Path, tuple[str, bool]],
        trajectory: TrajectoryWriter,
        *,
        purpose: str,
    ) -> None:
        self.config = config
        self.mounts = mounts
        self.trajectory = trajectory
        self.purpose = purpose
        self.name = f"gdpval-{purpose}-{secrets.token_hex(6)}"
        self.started = False
        self.tool_index = 0

    def __enter__(self) -> DockerSandbox:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def start(self) -> None:
        command = [
            "docker",
            "run",
            "--detach",
            "--rm",
            "--name",
            self.name,
            "--label",
            "gdpval.reproduction=true",
            "--label",
            f"gdpval.purpose={self.purpose}",
            "--cpus",
            str(self.config.sandbox.cpus),
            "--memory",
            self.config.sandbox.memory,
            "--pids-limit",
            str(self.config.sandbox.pids_limit),
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--tmpfs",
            "/tmp:rw,exec,nosuid,size=4g",
        ]
        if not self.config.agent.enable_container_network:
            command += ["--network", "none"]
        for host, (container_path, readonly) in self.mounts.items():
            host = host.resolve()
            mount_spec = f"type=bind,src={host},dst={container_path}"
            if readonly:
                mount_spec += ",readonly"
            command += ["--mount", mount_spec]
        command += [self.config.sandbox.image, "sleep", "infinity"]
        result = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
        self.trajectory.append(
            "sandbox_start",
            container_name=self.name,
            image=self.config.sandbox.image,
            command=command,
            exit_code=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
        )
        if result.returncode != 0:
            raise RuntimeError(f"failed to start Docker sandbox: {result.stderr.strip()}")
        self.started = True

    def close(self) -> None:
        if not self.started:
            return
        result = subprocess.run(
            ["docker", "rm", "--force", self.name],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.trajectory.append(
            "sandbox_stop",
            container_name=self.name,
            exit_code=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
        )
        self.started = False

    def shell(
        self,
        command: str,
        *,
        timeout_seconds: int | None = None,
        working_directory: str = "/workspace",
        tool_name: str = "shell",
        model_call_id: str | None = None,
    ) -> ShellResult:
        if not self.started:
            raise RuntimeError("sandbox is not running")
        if not working_directory.startswith("/workspace"):
            raise ValueError("working_directory must be under /workspace")
        requested_timeout = timeout_seconds or self.config.agent.shell_timeout_seconds
        timeout = max(
            1,
            min(int(requested_timeout), int(self.config.agent.shell_timeout_seconds)),
        )
        self.tool_index += 1
        call_id = f"{tool_name}-{self.tool_index:04d}"
        self.trajectory.append(
            "tool_start",
            tool=tool_name,
            tool_call_id=call_id,
            model_call_id=model_call_id,
            arguments={
                "command": command,
                "working_directory": working_directory,
                "timeout_seconds": timeout,
            },
        )
        docker_command = [
            "docker",
            "exec",
            "--workdir",
            working_directory,
            self.name,
            "/bin/bash",
            "-lc",
            command,
        ]
        start = time.monotonic()
        try:
            completed = subprocess.run(
                docker_command,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
            stdout = completed.stdout.decode("utf-8", errors="replace")
            stderr = completed.stderr.decode("utf-8", errors="replace")
            result = ShellResult(
                command=command,
                working_directory=working_directory,
                exit_code=completed.returncode,
                stdout=stdout,
                stderr=stderr,
                timed_out=False,
                duration_seconds=time.monotonic() - start,
            )
        except subprocess.TimeoutExpired as exc:
            stdout_bytes = exc.stdout or b""
            stderr_bytes = exc.stderr or b""
            if isinstance(stdout_bytes, str):
                stdout_bytes = stdout_bytes.encode("utf-8", errors="surrogateescape")
            if isinstance(stderr_bytes, str):
                stderr_bytes = stderr_bytes.encode("utf-8", errors="surrogateescape")
            result = ShellResult(
                command=command,
                working_directory=working_directory,
                exit_code=None,
                stdout=stdout_bytes.decode("utf-8", errors="replace"),
                stderr=stderr_bytes.decode("utf-8", errors="replace"),
                timed_out=True,
                duration_seconds=time.monotonic() - start,
            )

        stdout_artifact = self.trajectory.save_text_artifact(f"{call_id}.stdout.txt", result.stdout)
        stderr_artifact = self.trajectory.save_text_artifact(f"{call_id}.stderr.txt", result.stderr)
        self.trajectory.append(
            "tool_end",
            tool=tool_name,
            tool_call_id=call_id,
            model_call_id=model_call_id,
            exit_code=result.exit_code,
            timed_out=result.timed_out,
            duration_seconds=result.duration_seconds,
            stdout=result.stdout,
            stderr=result.stderr,
            stdout_artifact=stdout_artifact,
            stderr_artifact=stderr_artifact,
            stdout_sha256=sha256_bytes(result.stdout.encode("utf-8", errors="surrogateescape")),
            stderr_sha256=sha256_bytes(result.stderr.encode("utf-8", errors="surrogateescape")),
        )
        return result


def make_writable_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o777)
