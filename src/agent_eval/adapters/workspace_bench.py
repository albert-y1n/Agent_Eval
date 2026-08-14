from __future__ import annotations

import binascii
import hashlib
import json
import mmap
import os
import shutil
import struct
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any

import requests
from remotezip import RemoteZip

from ..deepseek import claude_code_env
from ..process import run_command
from ..trajectory.normalizers import events_from_execution_trace
from ..trajectory.schema import TrajectoryDocument, TrajectoryEvent
from .base import BenchmarkAdapter
from .common import basic_doctor


class WorkspaceBenchAdapter(BenchmarkAdapter):
    name = "workspace_bench"

    @property
    def eval_root(self) -> Path:
        return self.source_root / "evaluation"

    @property
    def native_copy(self) -> Path:
        return self.paths.raw_dir / "workspace-bench-native"

    def alignment_contract(self) -> dict[str, Any]:
        return {
            "schema": "agent-eval.alignment.v1",
            "benchmark": "Workspace-Bench",
            "claim": "Official ClaudeCode generation path and official rubric judge path.",
            "official_harness": True,
            "official_environment": True,
            "official_verifier": True,
            "preserved": [
                "official ClaudeCode.js / Claude Agent SDK wrapper",
                "official task prompt and workspace construction",
                "fresh constrained Docker container per task",
                "official agent_as_a_judge.py rubric evaluation",
                "official rubric pass-rate aggregation",
            ],
            "requested_deviations": [
                "generation model=deepseek-v4-flash",
                "judge model=deepseek-v4-flash",
                "CLAUDE_CODE_EFFORT_LEVEL=max",
                (
                    "container compatibility fix: only the selected task workdir is overlaid "
                    "read-write; the repository remains read-only"
                ),
            ],
            "comparable_scope": "official harness/evaluator condition with a new model endpoint",
        }

    def doctor(self) -> dict[str, Any]:
        report = basic_doctor(
            self,
            commands=["git", "docker", "node", "npm", "python3"],
            probe_anthropic=True,
        )
        required = [
            "evaluation/scripts/run_isolated_benchmark.py",
            "evaluation/src/agents/claudecode.py",
            "evaluation/src/agent_as_a_judge.py",
            "evaluation/docker/docker-compose.yaml",
            "evaluation/baselines/ClaudeCode.js",
        ]
        missing = [item for item in required if not (self.source_root / item).exists()]
        report["required_files"] = {item: item not in missing for item in required}
        report["errors"].extend(f"missing source file: {item}" for item in missing)
        invariants = {
            "claude_code_family": self.config.harness.family == "claude_code",
            "official_implementation": self.config.harness.implementation
            == "workspace_native_claudecode",
            "reasoning_max": self.config.model.reasoning_effort == "max",
            "english_data": self.config.benchmark.settings.get("language", "en") == "en",
            "supported_split": self.config.benchmark.split in {"lite", "full"},
            "container_isolation": self.config.benchmark.settings.get("task_isolation", "container")
            == "container",
        }
        report["alignment_invariants"] = invariants
        report["errors"].extend(
            f"alignment invariant failed: {key}" for key, ok in invariants.items() if not ok
        )
        report["ok"] = not report["errors"]
        return report

    def _write_runtime_env(self) -> Path:
        values = claude_code_env(self.config.model)
        values.update(
            {
                "DEEPSEEK_ANTHROPIC_BASE_URL": self.config.model.anthropic_base_url,
                "DEEPSEEK_ANTHROPIC_MODEL": self.config.model.name,
                "DEEPSEEK_API_KEY": os.environ[self.config.model.api_key_env],
                "JUDGE_BASE_URL": self.config.model.anthropic_base_url,
                "JUDGE_MODEL": self.config.model.name,
                "JUDGE_API_KEY": os.environ[self.config.model.api_key_env],
            }
        )
        path = self.eval_root / ".env"
        path.write_text("".join(f"{key}={value}\n" for key, value in sorted(values.items())))
        path.chmod(0o600)
        return path

    def _configure_docker_transport(self) -> None:
        """Use reachable package mirrors without changing installed versions."""

        dockerfile = self.eval_root / "docker" / "Dockerfile"
        original = dockerfile.read_text(encoding="utf-8")
        marker = "ENV CODEX_SANDBOX_MODE=danger-full-access\n"
        replacement = (
            marker
            + "ENV PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple\n"
            + "ENV npm_config_registry=https://registry.npmmirror.com\n\n"
            + "# Transport-only mirror override for the evaluation host.\n"
            + "RUN if [ -f /etc/apt/sources.list.d/debian.sources ]; then \\\n"
            + "      sed -i \\\n"
            + "        -e 's|http://deb.debian.org/debian-security|"
            + "http://mirrors.aliyun.com/debian-security|g' \\\n"
            + "        -e 's|http://deb.debian.org/debian|"
            + "http://mirrors.aliyun.com/debian|g' \\\n"
            + "        /etc/apt/sources.list.d/debian.sources; \\\n"
            + "    fi\n"
        )
        updated = original
        if marker in updated and "Transport-only mirror override" not in updated:
            updated = updated.replace(marker, replacement, 1)
        updated = updated.replace(
            "https://mirrors.aliyun.com/debian", "http://mirrors.aliyun.com/debian"
        )
        if updated != original:
            dockerfile.write_text(updated, encoding="utf-8")
        record = {
            "dockerfile": str(dockerfile),
            "transport_only": True,
            "changed": updated != original,
            "debian_mirror": "http://mirrors.aliyun.com/debian",
            "pip_index": "https://pypi.tuna.tsinghua.edu.cn/simple",
            "npm_registry": "https://registry.npmmirror.com",
            "original_sha256": hashlib.sha256(original.encode()).hexdigest(),
            "effective_sha256": hashlib.sha256(updated.encode()).hexdigest(),
        }
        (self.paths.raw_dir / "workspace-docker-transport.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def _configure_isolated_workdir_mount(self) -> None:
        """Make only the prepared task workdir writable in the task container."""

        path = self.eval_root / "scripts" / "run_isolated_benchmark.py"
        source = path.read_text(encoding="utf-8")
        changed = False
        concurrency_import = "from concurrent.futures import ThreadPoolExecutor\n"
        if concurrency_import not in source:
            source = source.replace("import argparse\n", "import argparse\n" + concurrency_import, 1)
            changed = True
        if "import yaml\n" not in source:
            source = source.replace("import uuid\n", "import uuid\n\nimport yaml\n", 1)
            changed = True

        signature = "    service_env: dict[str, str] | None = None,\n) -> list[str]:"
        signature_replacement = (
            "    service_env: dict[str, str] | None = None,\n"
            "    volumes: list[str] | None = None,\n"
            ") -> list[str]:"
        )
        if signature in source:
            source = source.replace(signature, signature_replacement, 1)
            changed = True

        service_append = (
            "    for key, value in sorted((service_env or {}).items()):\n"
            '        out.extend(["-e", f"{key}={value}"])\n'
            "    out.append(service)\n"
        )
        service_append_replacement = (
            "    for key, value in sorted((service_env or {}).items()):\n"
            '        out.extend(["-e", f"{key}={value}"])\n'
            "    for volume in volumes or []:\n"
            '        out.extend(["--volume", volume])\n'
            "    out.append(service)\n"
        )
        if service_append in source:
            source = source.replace(service_append, service_append_replacement, 1)
            changed = True

        helper_marker = "\ndef main() -> int:\n"
        helper = r"""

_CONTAINER_EVAL_ROOT = Path("/workspace/Workspace-Bench/evaluation")


def _host_path(eval_root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        try:
            path = path.relative_to(_CONTAINER_EVAL_ROOT)
        except ValueError as exc:
            raise ValueError(f"path is outside the evaluation root: {value}") from exc
    return (eval_root / path).resolve()


def _task_workdir_volume(
    eval_root: Path, *, config_path: str, task_id: str, dataset: str
) -> str:
    config = yaml.safe_load(_host_path(eval_root, config_path).read_text(encoding="utf-8"))
    fs_map_path = _host_path(eval_root, str(config["fs_map_file"]))
    fs_map = json.loads(fs_map_path.read_text(encoding="utf-8"))
    task_root = eval_root / ("tasks" if dataset == "full" else "tasks_lite")
    metadata = json.loads((task_root / task_id / "metadata.json").read_text(encoding="utf-8"))
    file_system = str(metadata.get("file_system") or metadata.get("user_profit") or "")
    workdir_value = str((fs_map.get("work_dir") or {}).get(file_system) or "")
    if not workdir_value:
        raise ValueError(f"missing workdir for task {task_id} file system {file_system!r}")
    host_workdir = _host_path(eval_root, workdir_value)
    if not host_workdir.is_dir():
        raise ValueError(f"prepared task workdir does not exist: {host_workdir}")
    container_workdir = Path(workdir_value)
    if not container_workdir.is_absolute():
        container_workdir = _CONTAINER_EVAL_ROOT / container_workdir
    return f"{host_workdir}:{container_workdir}:rw"
"""
        if "def _task_workdir_volume(" not in source:
            if helper_marker not in source:
                raise RuntimeError("Workspace-Bench isolated launcher main marker changed upstream")
            source = source.replace(helper_marker, helper + helper_marker, 1)
            changed = True

        task_call = (
            "            service_env={\n"
            '                "WORKSPACE_BENCH_TASK_CONTAINER_NAME": name,\n'
            '                "WORKSPACE_BENCH_TASK_IMAGE_DIGEST": image_digest,\n'
            "            },\n"
            "        )\n"
        )
        task_call_replacement = (
            "            service_env={\n"
            '                "WORKSPACE_BENCH_TASK_CONTAINER_NAME": name,\n'
            '                "WORKSPACE_BENCH_TASK_IMAGE_DIGEST": image_digest,\n'
            "            },\n"
            "            volumes=[\n"
            "                _task_workdir_volume(\n"
            "                    eval_root, config_path=config_path, task_id=task_id, dataset=dataset\n"
            "                )\n"
            "            ],\n"
            "        )\n"
        )
        if task_call in source:
            source = source.replace(task_call, task_call_replacement, 1)
            changed = True

        parser_marker = (
            '    parser.add_argument("--task-storage-mb", type=int, '
            'default=DEFAULT_RESOURCES["storage_mb"])\n'
        )
        parser_replacement = parser_marker + (
            '    parser.add_argument("--task-workers", type=int, default=1)\n'
        )
        if parser_marker in source and 'parser.add_argument("--task-workers"' not in source:
            source = source.replace(parser_marker, parser_replacement, 1)
            changed = True

        serial_loop = '''    failures = 0
    for task_id, config_path in zip(task_ids, configs):
        name = f"workspace-bench-task-{_safe_name(task_id)}-{uuid.uuid4().hex[:8]}"
        task_env = dict(env)
        task_env["WORKSPACE_BENCH_TASK_CONTAINER_NAME"] = name
        command = _compose_command(
            compose_file,
            "workspace-bench-task",
            [
                "python3",
                "-u",
                "/workspace/Workspace-Bench/evaluation/src/task_container_entry.py",
                "--run-config",
                config_path,
                "--task-id",
                task_id,
            ],
            container_name=name,
            service_env={
                "WORKSPACE_BENCH_TASK_CONTAINER_NAME": name,
                "WORKSPACE_BENCH_TASK_IMAGE_DIGEST": image_digest,
            },
            volumes=[
                _task_workdir_volume(
                    eval_root, config_path=config_path, task_id=task_id, dataset=dataset
                )
            ],
        )
        result = _run(command, cwd=eval_root, env=task_env)
        if result.returncode != 0:
            failures += 1
'''
        parallel_loop = '''    def execute_task(job: tuple[str, str]) -> int:
        task_id, config_path = job
        name = f"workspace-bench-task-{_safe_name(task_id)}-{uuid.uuid4().hex[:8]}"
        task_env = dict(env)
        task_env["WORKSPACE_BENCH_TASK_CONTAINER_NAME"] = name
        command = _compose_command(
            compose_file,
            "workspace-bench-task",
            [
                "python3",
                "-u",
                "/workspace/Workspace-Bench/evaluation/src/task_container_entry.py",
                "--run-config",
                config_path,
                "--task-id",
                task_id,
            ],
            container_name=name,
            service_env={
                "WORKSPACE_BENCH_TASK_CONTAINER_NAME": name,
                "WORKSPACE_BENCH_TASK_IMAGE_DIGEST": image_digest,
            },
            volumes=[
                _task_workdir_volume(
                    eval_root, config_path=config_path, task_id=task_id, dataset=dataset
                )
            ],
        )
        return _run(command, cwd=eval_root, env=task_env).returncode

    jobs = list(zip(task_ids, configs))
    workers = max(1, min(args.task_workers, len(jobs)))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        returncodes = list(executor.map(execute_task, jobs))
    failures = sum(code != 0 for code in returncodes)
'''
        if serial_loop in source:
            source = source.replace(serial_loop, parallel_loop, 1)
            changed = True

        required = [
            "from concurrent.futures import ThreadPoolExecutor",
            "import yaml",
            "volumes: list[str] | None = None",
            "def _task_workdir_volume(",
            "volumes=[",
            'parser.add_argument("--task-workers"',
            "with ThreadPoolExecutor(max_workers=workers)",
        ]
        missing = [needle for needle in required if needle not in source]
        if missing:
            raise RuntimeError(f"failed to patch Workspace-Bench task workdir mount: {missing}")
        path.write_text(source, encoding="utf-8")
        record = {
            "file": str(path),
            "changed": changed,
            "repository_mount": "read-only",
            "task_workdir_mount": "selected task only, read-write",
            "reason": "official isolated launcher writes model_output inside the prepared workdir",
        }
        (self.paths.raw_dir / "workspace-isolated-workdir.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def _find_output(self) -> Path | None:
        output = self.eval_root / "output"
        candidates = sorted(
            output.glob("ClaudeCode--DeepSeek-V4-Flash--*"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        return candidates[0] if candidates else None

    def _expected_task_count(self) -> int:
        if self.config.benchmark.task_ids:
            return len(self.config.benchmark.task_ids)
        if self.config.benchmark.limit:
            return self.config.benchmark.limit
        if self.config.run.mode == "smoke":
            return 1
        task_root = self.eval_root / (
            "tasks" if self.config.benchmark.split == "full" else "tasks_lite"
        )
        return sum(1 for path in task_root.iterdir() if (path / "metadata.json").is_file())

    def _copy_native_output(self, native: Path) -> None:
        if self.native_copy.exists():
            shutil.rmtree(self.native_copy)
        # The official judge view intentionally contains absolute container
        # symlinks to inputs and candidate_output. Preserve those links instead
        # of dereferencing paths that do not exist in the host namespace.
        shutil.copytree(native, self.native_copy, symlinks=True)

    def _summarize_native(
        self,
        native: Path,
        *,
        generation_exit: bool,
        judge_exit: bool,
        smoke_assets: dict[str, Any] | None,
        resumed: bool,
    ) -> dict[str, Any]:
        self._copy_native_output(native)
        task_dirs = [path for path in self.native_copy.iterdir() if (path / "agent.json").exists()]
        judge_files = [file for task in task_dirs for file in task.glob("rubrics_judge--*.json")]
        isolation_records = [
            task / "raw" / "container-isolation.json"
            for task in task_dirs
            if (task / "raw" / "container-isolation.json").is_file()
        ]
        expected = self._expected_task_count()
        checks = {
            "generation_exit": generation_exit,
            "judge_exit": judge_exit,
            "task_count": len(task_dirs) == expected,
            "judge_outputs": len(judge_files) == len(task_dirs),
            "isolation_records": len(isolation_records) == len(task_dirs),
            "effort_env": self.config.model.reasoning_effort == "max",
        }
        return {
            "ok": all(checks.values()),
            "checks": checks,
            "task_count": len(task_dirs),
            "native_result": str(self.native_copy),
            "smoke_assets": smoke_assets,
            "resumed_from_native_result": resumed,
        }

    def _download_task_assets(self, env: dict[str, str]) -> tuple[bool, list[dict[str, Any]]]:
        attempts: list[dict[str, Any]] = []
        for attempt in range(1, 13):
            result = run_command(
                [
                    "python3",
                    "scripts/download_hf_assets.py",
                    "--language",
                    str(self.config.benchmark.settings.get("language", "en")),
                    "--lite",
                    "--max-workers",
                    env["HF_HUB_MAX_WORKERS"],
                ],
                cwd=self.eval_root,
                env=env,
                log_dir=self.paths.raw_dir,
                label=f"workspace-download-tasks-{attempt:02d}",
                timeout_seconds=21600,
            )
            attempts.append(
                {
                    "attempt": attempt,
                    "returncode": result.returncode,
                    "duration_seconds": result.duration_seconds,
                }
            )
            if result.returncode == 0:
                return True, attempts
            time.sleep(min(attempt * 3, 30))
        return False, attempts

    def _selected_smoke_metadata(self) -> dict[str, Any]:
        task_ids = self.config.benchmark.task_ids
        if len(task_ids) != 1:
            raise RuntimeError("Workspace-Bench smoke must pin exactly one task id")
        metadata_path = self.eval_root / "tasks_lite" / task_ids[0] / "metadata.json"
        if not metadata_path.is_file():
            raise RuntimeError(f"Workspace-Bench metadata is missing: {metadata_path}")
        return json.loads(metadata_path.read_text(encoding="utf-8"))

    def _prepare_smoke_workspace(self, env: dict[str, str]) -> dict[str, Any]:
        metadata = self._selected_smoke_metadata()
        persona = str(metadata.get("persona") or "")
        mapping = {
            "Product Manager": ("ProductManager_Workdir", "chanpin_raw"),
            "Backend Developer": ("BackendDeveloper_Workdir", "kaifa_raw"),
            "Researcher": ("Research_Workdir", "research_raw"),
            "Operations Manager": ("OperationsManager_Workdir", "yunying_raw"),
            "Logistics Manager": ("LogisticsManager_Workdir", "houqin_raw"),
        }
        if persona not in mapping:
            raise RuntimeError(f"unsupported Workspace-Bench persona: {persona}")
        archive_prefix, raw_name = mapping[persona]
        endpoint = env["HF_ENDPOINT"].rstrip("/")
        url = (
            f"{endpoint}/datasets/Workspace-Bench/Workspace-Bench-Workspaces/"
            "resolve/main/filesys_en.zip"
        )
        response = requests.head(url, allow_redirects=True, timeout=60)
        response.raise_for_status()
        resolved_revision = response.headers.get("x-repo-commit") or "unknown"
        cache_root = (
            self.paths.cache_dir
            / "workspace-bench"
            / "filesys-en"
            / resolved_revision
            / archive_prefix
        )
        marker = cache_root / ".agent-eval-complete.json"
        if not marker.is_file():
            if cache_root.exists():
                shutil.rmtree(cache_root)
            cache_root.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=cache_root.parent) as temporary:
                temporary_root = Path(temporary)
                session = requests.Session()
                with RemoteZip(url, session=session) as archive:
                    members = [
                        item
                        for item in archive.infolist()
                        if item.filename == f"{archive_prefix}/"
                        or item.filename.startswith(f"{archive_prefix}/")
                    ]
                    if not members:
                        raise RuntimeError(
                            f"Workspace-Bench archive has no {archive_prefix} directory"
                        )
                    file_members = [item for item in members if not item.is_dir()]
                    range_start = min(item.header_offset for item in file_members)
                    range_end = (
                        max(
                            item.header_offset
                            + 30
                            + len(item.filename.encode("utf-8"))
                            + len(item.extra)
                            + item.compress_size
                            for item in file_members
                        )
                        + 64 * 1024
                    )
                range_path = temporary_root / "persona-range.bin"
                range_response = session.get(
                    url,
                    headers={"Range": f"bytes={range_start}-{range_end - 1}"},
                    allow_redirects=True,
                    stream=True,
                    timeout=(30, 300),
                )
                if range_response.status_code != 206:
                    raise RuntimeError(
                        "Workspace-Bench archive server did not honor the persona byte range: "
                        f"HTTP {range_response.status_code}"
                    )
                with range_path.open("wb") as handle:
                    for chunk in range_response.iter_content(chunk_size=8 * 1024 * 1024):
                        if chunk:
                            handle.write(chunk)
                expected_range_bytes = range_end - range_start
                if range_path.stat().st_size != expected_range_bytes:
                    raise RuntimeError(
                        "Workspace-Bench persona range size mismatch: "
                        f"expected={expected_range_bytes}, actual={range_path.stat().st_size}"
                    )
                extracted = temporary_root / archive_prefix
                extracted.mkdir(parents=True)
                with (
                    range_path.open("rb") as range_handle,
                    mmap.mmap(range_handle.fileno(), 0, access=mmap.ACCESS_READ) as payload,
                ):
                    for item in file_members:
                        local_offset = item.header_offset - range_start
                        header = payload[local_offset : local_offset + 30]
                        if len(header) != 30:
                            raise RuntimeError(f"truncated ZIP header for {item.filename}")
                        values = struct.unpack("<IHHHHHIIIHH", header)
                        if values[0] != 0x04034B50:
                            raise RuntimeError(f"invalid ZIP header for {item.filename}")
                        name_length, extra_length = values[-2:]
                        data_start = local_offset + 30 + name_length + extra_length
                        compressed = payload[data_start : data_start + item.compress_size]
                        if item.compress_type == 0:
                            content = bytes(compressed)
                        elif item.compress_type == 8:
                            content = zlib.decompress(compressed, -15)
                        else:
                            raise RuntimeError(
                                f"unsupported compression type {item.compress_type} "
                                f"for {item.filename}"
                            )
                        if len(content) != item.file_size:
                            raise RuntimeError(f"uncompressed size mismatch for {item.filename}")
                        if (binascii.crc32(content) & 0xFFFFFFFF) != item.CRC:
                            raise RuntimeError(f"CRC mismatch for {item.filename}")
                        relative = Path(item.filename).relative_to(archive_prefix)
                        destination = extracted / relative
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        destination.write_bytes(content)
                if not extracted.is_dir():
                    raise RuntimeError("selective Workspace-Bench extraction failed")
                range_path.unlink()
                shutil.move(str(extracted), cache_root)
            marker.write_text(
                json.dumps(
                    {
                        "repo_id": "Workspace-Bench/Workspace-Bench-Workspaces",
                        "resolved_revision": resolved_revision,
                        "archive": "filesys_en.zip",
                        "archive_prefix": archive_prefix,
                        "task_id": self.config.benchmark.task_ids[0],
                        "persona": persona,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
        filesys = self.eval_root / "filesys"
        filesys.mkdir(parents=True, exist_ok=True)
        raw_names = ["chanpin_raw", "kaifa_raw", "research_raw", "yunying_raw", "houqin_raw"]
        for name in raw_names:
            destination = filesys / name
            if destination.exists():
                shutil.rmtree(destination)
            if name == raw_name:
                shutil.copytree(cache_root, destination, copy_function=os.link)
            else:
                destination.mkdir(parents=True)
        (filesys / ".workspace_bench_language").write_text("en\n", encoding="utf-8")
        record = {
            "task_id": self.config.benchmark.task_ids[0],
            "persona": persona,
            "raw_workspace": raw_name,
            "archive_prefix": archive_prefix,
            "resolved_revision": resolved_revision,
            "cache_path": str(cache_root),
            "optimization": (
                "Smoke-only selective extraction of the exact official persona workspace; "
                "the four unused persona roots are empty because the pinned smoke task cannot access them."
            ),
        }
        (self.paths.raw_dir / "workspace-smoke-assets.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return record

    def run(self) -> dict[str, Any]:
        env_path = self._write_runtime_env()
        self._configure_docker_transport()
        self._configure_isolated_workdir_mount()
        env = claude_code_env(self.config.model)
        env.update(
            {
                "HF_ENDPOINT": os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
                "HF_HUB_DISABLE_XET": "1",
                "HF_HUB_MAX_WORKERS": "1",
                "PIP_INDEX_URL": "https://pypi.tuna.tsinghua.edu.cn/simple",
                "UV_INDEX_URL": "https://pypi.tuna.tsinghua.edu.cn/simple",
                "npm_config_registry": "https://registry.npmmirror.com",
            }
        )
        if os.environ.get("HF_TOKEN"):
            env["HF_TOKEN"] = os.environ["HF_TOKEN"]
        try:
            if self.config.run.mode == "smoke":
                downloaded, attempts = self._download_task_assets(env)
                if not downloaded:
                    return {"ok": False, "phase": "download", "attempts": attempts}
                smoke_assets = self._prepare_smoke_workspace(env)
            else:
                dataset_flag = (
                    "--full" if self.config.benchmark.split == "full" else "--lite"
                )
                download = run_command(
                    [
                        "python3",
                        "scripts/download_hf_assets.py",
                        "--language",
                        str(self.config.benchmark.settings.get("language", "en")),
                        dataset_flag,
                        "--workspaces",
                        "--max-workers",
                        env["HF_HUB_MAX_WORKERS"],
                    ],
                    cwd=self.eval_root,
                    env=env,
                    log_dir=self.paths.raw_dir,
                    label="workspace-download",
                    timeout_seconds=21600,
                )
                if download.returncode != 0:
                    return {
                        "ok": False,
                        "phase": "download",
                        "returncode": download.returncode,
                    }
                smoke_assets = None
            native = self._find_output()
            if self.config.execution.resume and native is not None:
                task_dirs = [path for path in native.iterdir() if (path / "agent.json").exists()]
                judge_files = [
                    file for task in task_dirs for file in task.glob("rubrics_judge--*.json")
                ]
                if len(task_dirs) == self._expected_task_count() and len(judge_files) == len(
                    task_dirs
                ):
                    return self._summarize_native(
                        native,
                        generation_exit=True,
                        judge_exit=True,
                        smoke_assets=smoke_assets,
                        resumed=True,
                    )
            build = run_command(
                [
                    "docker",
                    "compose",
                    "-f",
                    "docker/docker-compose.yaml",
                    "build",
                    "workspace-bench",
                ],
                cwd=self.eval_root,
                env=env,
                log_dir=self.paths.raw_dir,
                label="workspace-docker-build",
                timeout_seconds=7200,
            )
            if build.returncode != 0:
                return {"ok": False, "phase": "docker-build", "returncode": build.returncode}
            bootstrap = run_command(
                [
                    "docker",
                    "compose",
                    "-f",
                    "docker/docker-compose.yaml",
                    "run",
                    "--rm",
                    "workspace-bench",
                    "bash",
                    "/workspace/Workspace-Bench/evaluation/docker/bootstrap.sh",
                ],
                cwd=self.eval_root,
                env=env,
                log_dir=self.paths.raw_dir,
                label="workspace-bootstrap",
                timeout_seconds=3600,
            )
            if bootstrap.returncode != 0:
                return {"ok": False, "phase": "bootstrap", "returncode": bootstrap.returncode}
            command = [
                "python3",
                "scripts/run_isolated_benchmark.py",
                "--task-workers",
                str(self.config.execution.concurrency),
                "--task-cpus",
                str(self.config.benchmark.settings.get("task_cpus", 2)),
                "--task-memory-mb",
                str(self.config.benchmark.settings.get("task_memory_mb", 8192)),
                "--task-pids",
                str(self.config.benchmark.settings.get("task_pids", 512)),
                "--task-storage-mb",
                str(self.config.benchmark.settings.get("task_storage_mb", 20480)),
                "--harness",
                "claudecode",
                "--model",
                "deepseek-v4-flash",
                "--provider-type",
                "anthropic",
                "--model-id",
                self.config.model.name,
                "--model-name",
                "DeepSeek-V4-Flash",
                "--env-prefix",
                "DEEPSEEK",
                "--dataset",
                "smoke" if self.config.run.mode == "smoke" else self.config.benchmark.split,
                "--timeout-sec",
                str(self.config.harness.timeout_seconds),
            ]
            if self.config.benchmark.limit and not self.config.benchmark.task_ids:
                command.extend(["--task-limit", str(self.config.benchmark.limit)])
            if self.config.benchmark.task_ids:
                command.extend(["--task-ids", *self.config.benchmark.task_ids])
            generation = run_command(
                command,
                cwd=self.eval_root,
                env=env,
                log_dir=self.paths.raw_dir,
                label="workspace-generation",
                timeout_seconds=self.config.harness.timeout_seconds
                * max(
                    1,
                    (
                        self._expected_task_count()
                        + self.config.execution.concurrency
                        - 1
                    )
                    // self.config.execution.concurrency,
                ),
            )
            native = self._find_output()
            if generation.returncode != 0 or native is None:
                return {"ok": False, "phase": "generation", "returncode": generation.returncode}
            judge = run_command(
                [
                    "docker",
                    "compose",
                    "-f",
                    "docker/docker-compose.yaml",
                    "run",
                    "--rm",
                    "workspace-bench",
                    "python3",
                    "-u",
                    "/workspace/Workspace-Bench/evaluation/src/agent_as_a_judge.py",
                    "--task-dir",
                    f"/workspace/Workspace-Bench/evaluation/output/{native.name}",
                    "--eval-yaml",
                    "/workspace/Workspace-Bench/evaluation/runs/judge.yaml",
                    "--overwrite",
                    "--parallel",
                    "--workers",
                    str(self.config.execution.concurrency),
                ],
                cwd=self.eval_root,
                env=env,
                log_dir=self.paths.raw_dir,
                label="workspace-judge",
                timeout_seconds=self.config.harness.timeout_seconds
                * max(
                    1,
                    (
                        self._expected_task_count()
                        + self.config.execution.concurrency
                        - 1
                    )
                    // self.config.execution.concurrency,
                ),
            )
            return self._summarize_native(
                native,
                generation_exit=generation.returncode == 0,
                judge_exit=judge.returncode == 0,
                smoke_assets=smoke_assets,
                resumed=False,
            )
        finally:
            env_path.unlink(missing_ok=True)

    def normalize(self) -> list[TrajectoryDocument]:
        documents: list[TrajectoryDocument] = []
        for task_dir in sorted(self.native_copy.iterdir()):
            agent_path = task_dir / "agent.json"
            if not agent_path.exists():
                continue
            agent = json.loads(agent_path.read_text(encoding="utf-8"))
            trace = (agent.get("trace") or {}).get("executionTrace") or []
            events = events_from_execution_trace(trace)
            judge_files = sorted(task_dir.glob("rubrics_judge--*.json"))
            judge = json.loads(judge_files[-1].read_text()) if judge_files else {}
            summary = judge.get("summary") or {}
            total = int(summary.get("total") or 0)
            passed = int(summary.get("passed") or 0)
            score = passed / total if total else 0.0
            events.append(
                TrajectoryEvent(
                    seq=len(events),
                    type="score",
                    content={"rubric_pass_rate": score, "rubric_summary": summary},
                )
            )
            task_id = str(agent.get("caseId") or task_dir.name)
            documents.append(
                TrajectoryDocument(
                    trajectory_id=f"{self.paths.run_id}:{task_id}",
                    run_id=self.paths.run_id,
                    benchmark="workspace_bench",
                    task_id=task_id,
                    model=self.config.model.name,
                    harness_family=self.config.harness.family,
                    harness_implementation=self.config.harness.implementation,
                    status=str(agent.get("status") or "unknown"),
                    score=score,
                    events=events,
                    raw_artifacts=[str(agent_path), *[str(path) for path in judge_files]],
                    metadata={
                        "official_metric": "rubric_pass_rate",
                        "output_manifest": ((agent.get("trace") or {}).get("outputs") or {}).get(
                            "outputManifest"
                        ),
                        "judge": judge.get("judge"),
                    },
                )
            )
        return documents
