from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ..deepseek import claude_code_env, write_claude_env_audit
from ..process import run_command
from ..trajectory.normalizers import events_from_claude_stream
from ..trajectory.schema import TrajectoryDocument, TrajectoryEvent
from .base import BenchmarkAdapter
from .common import basic_doctor

SUBSETS = {"code", "office", "sec", "web"}
HARBOR_VERSION = "0.18.0"
HARBOR_ARCHIVE_SHA256 = "28bb4f9ac73e793ac26c71d77b7aa741edf9a1788528e2e043eae9b0d9d9ce9f"
HARBOR_ARCHIVE_URL = (
    "https://gh-proxy.com/https://github.com/harbor-framework/harbor/"
    "archive/refs/tags/v0.18.0.tar.gz"
)
HARBOR_GIT_SOURCE = (
    'harbor = { git = "https://github.com/harbor-framework/harbor.git", tag = "v0.18.0" }'
)
HARNESS_IMAGE = "workbuddy-bench/harness/claude-code:2.1.187"


class WorkBuddyAdapter(BenchmarkAdapter):
    name = "workbuddy"

    @property
    def subset(self) -> str:
        value = str(self.config.benchmark.settings.get("subset", "code"))
        if value not in SUBSETS:
            raise ValueError(f"unsupported WorkBuddy subset: {value}")
        return value

    @property
    def dataset_dir(self) -> Path:
        return self.source_root / "datasets" / f"wb-bench-{self.subset}-v1.0" / "tasks"

    @property
    def native_dir(self) -> Path:
        return self.paths.raw_dir / "workbuddy-native"

    @property
    def model_config_path(self) -> Path:
        return self.source_root / "configs" / "models" / "agent-eval" / "deepseek-v4-flash.yaml"

    @property
    def job_slug(self) -> str:
        return f"agent-eval-{self.paths.run_id}"

    @property
    def job_config_path(self) -> Path:
        return self.source_root / "configs" / "jobs" / f"{self.job_slug}.yaml"

    def alignment_contract(self) -> dict[str, Any]:
        return {
            "schema": "agent-eval.alignment.v1",
            "benchmark": "WorkBuddy Bench",
            "claim": "Official WorkBuddy Claude Code harness, task Docker image, and native verifier.",
            "official_harness": True,
            "official_environment": True,
            "official_verifier": True,
            "preserved": [
                "repository CcAgent implementation rather than Harbor's generic Claude Code agent",
                "pinned split-mount Claude Code image filesystem and launcher",
                "Harbor per-trial task containers",
                "dataset-native CompositeVerifier or task-native verifier",
                "official task preparation and scoring policy",
                "ATIF and raw Claude stream artifacts",
            ],
            "requested_deviations": [
                "model=deepseek-v4-flash",
                "DeepSeek native Anthropic Messages endpoint",
                "CLAUDE_CODE_EFFORT_LEVEL=max",
                (
                    "one attempt for smoke; the full run keeps the official three-attempt "
                    "configuration"
                ),
                (
                    "host Docker compatibility delivery: the exact pinned harness image bytes "
                    "are bind-mounted read-only because this daemon rejects Compose image mounts"
                ),
            ],
            "subset": self.subset,
            "comparable_scope": (
                f"official {self.subset}-track evaluation"
                if self.config.run.mode == "full"
                else "smoke validation, not a reportable full WorkBuddy score"
            ),
        }

    def _write_configs(self, *, harness_bind_root: Path) -> None:
        self.model_config_path.parent.mkdir(parents=True, exist_ok=True)
        model_config = {
            "model": {
                "name": self.config.model.name,
                "protocols": ["anthropic"],
                "backend_url_env": "DEEPSEEK_ANTHROPIC_BASE_URL",
                "backend_key_env": self.config.model.api_key_env,
                "params": {"max_output_tokens": self.config.model.max_output_tokens},
            }
        }
        self.model_config_path.write_text(
            yaml.safe_dump(model_config, sort_keys=False), encoding="utf-8"
        )

        self.job_config_path.parent.mkdir(parents=True, exist_ok=True)
        selection: dict[str, Any]
        if self.config.benchmark.task_ids:
            selection = {"mode": "name", "names": self.config.benchmark.task_ids}
        elif self.config.benchmark.limit:
            selection = {"mode": "first", "count": self.config.benchmark.limit}
        else:
            selection = {"mode": "all"}
        job_config = {
            "model": "agent-eval/deepseek-v4-flash",
            "harness": f"claude-code/{self.config.harness.version or '2.1.187'}",
            "dataset": f"datasets/wb-bench-{self.subset}-v1.0/tasks",
            "harness_backend": "local",
            "model_connection": "direct",
            "jobs_dir": str(self.native_dir),
            "n_attempts": int(self.config.benchmark.settings.get("n_attempts", 1)),
            "task_selection": selection,
            "orchestrator_override": {
                "n_concurrent_trials": self.config.execution.concurrency,
                "environment_build_timeout_multiplier": float(
                    self.config.benchmark.settings.get("environment_build_timeout_multiplier", 6.0)
                ),
            },
            "environment_override": {
                "mounts": [
                    {
                        "type": "bind",
                        "source": str(harness_bind_root),
                        "target": "/opt/claude-code",
                        "read_only": True,
                        "bind": {"create_host_path": False},
                    }
                ]
            },
        }
        self.job_config_path.write_text(
            yaml.safe_dump(job_config, sort_keys=False), encoding="utf-8"
        )

    def _ensure_harbor_source(self) -> Path:
        vendor_root = self.paths.cache_dir / "vendor"
        checkout = vendor_root / f"harbor-{HARBOR_VERSION}"
        pyproject = checkout / "pyproject.toml"
        if not pyproject.is_file():
            vendor_root.mkdir(parents=True, exist_ok=True)
            archive = vendor_root / f"harbor-{HARBOR_VERSION}.tar.gz"
            if (
                not archive.is_file()
                or hashlib.sha256(archive.read_bytes()).hexdigest() != HARBOR_ARCHIVE_SHA256
            ):
                archive.unlink(missing_ok=True)
                download = run_command(
                    [
                        "curl",
                        "-fL",
                        "--retry",
                        "5",
                        "--retry-all-errors",
                        "--connect-timeout",
                        "20",
                        "--max-time",
                        "600",
                        "-o",
                        str(archive),
                        HARBOR_ARCHIVE_URL,
                    ],
                    cwd=self.paths.project_root,
                    env=None,
                    log_dir=self.paths.raw_dir,
                    label="workbuddy-harbor-download",
                    timeout_seconds=900,
                )
                if download.returncode != 0:
                    raise RuntimeError("failed to download pinned Harbor source archive")
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            if digest != HARBOR_ARCHIVE_SHA256:
                raise RuntimeError(f"Harbor archive checksum mismatch: {digest}")
            with tempfile.TemporaryDirectory(dir=vendor_root) as temporary:
                temporary_root = Path(temporary)
                with tarfile.open(archive, "r:gz") as bundle:
                    bundle.extractall(temporary_root, filter="data")
                extracted = temporary_root / f"harbor-{HARBOR_VERSION}"
                if not (extracted / "pyproject.toml").is_file():
                    raise RuntimeError("pinned Harbor archive has an unexpected layout")
                shutil.copytree(extracted, checkout)
        source = pyproject.read_text(encoding="utf-8")
        if f'version = "{HARBOR_VERSION}"' not in source:
            raise RuntimeError(f"unexpected Harbor source under {checkout}")
        provenance = {
            "version": HARBOR_VERSION,
            "git_commit": "527d50deb63a5d279e8c20593c18a2cbc7f61f9e",
            "archive_url": HARBOR_ARCHIVE_URL,
            "archive_sha256": HARBOR_ARCHIVE_SHA256,
            "path": str(checkout),
        }
        (self.paths.raw_dir / "workbuddy-harbor-source.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return checkout

    def _override_harbor_source(self, checkout: Path) -> None:
        pyproject = self.source_root / "pyproject.toml"
        source = pyproject.read_text(encoding="utf-8")
        replacement = f'harbor = {{ path = "{checkout}", editable = false }}'
        if HARBOR_GIT_SOURCE in source:
            pyproject.write_text(source.replace(HARBOR_GIT_SOURCE, replacement), encoding="utf-8")
        elif replacement not in source:
            raise RuntimeError("WorkBuddy Harbor source declaration changed upstream")

    def _configure_npm_mirror(self) -> None:
        dockerfile = (
            self.source_root / "configs" / "harnesses" / "claude-code" / "docker" / "Dockerfile"
        )
        source = dockerfile.read_text(encoding="utf-8")
        needle = (
            'RUN test -n "${CLAUDE_CODE_VERSION}" && \\\n'
            '    npm install -g "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}"'
        )
        replacement = (
            "RUN npm config set registry https://registry.npmmirror.com && \\\n"
            '    test -n "${CLAUDE_CODE_VERSION}" && \\\n'
            '    npm install -g "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}"'
        )
        if needle in source:
            dockerfile.write_text(source.replace(needle, replacement), encoding="utf-8")
        elif replacement not in source:
            raise RuntimeError("WorkBuddy Claude Code Dockerfile changed upstream")

    def _ensure_harness_bind_root(self) -> Path:
        """Export the pinned harness image for a read-only bind mount.

        Docker's containerd snapshotter on this host rejects Compose ``type=image``
        mounts because its generated overlayfs filename exceeds NAME_MAX. Exporting
        the exact image filesystem preserves the pinned CLI bytes while avoiding
        that daemon-specific mount path.
        """

        inspect = run_command(
            ["docker", "image", "inspect", HARNESS_IMAGE],
            cwd=self.source_root,
            env=None,
            log_dir=self.paths.raw_dir,
            label="workbuddy-harness-image-inspect",
            timeout_seconds=120,
        )
        if inspect.returncode != 0:
            build = run_command(
                [
                    "bash",
                    "scripts/harness/build-harness-mounts.sh",
                    "--harness",
                    f"claude-code/{self.config.harness.version or '2.1.187'}",
                ],
                cwd=self.source_root,
                env={"npm_config_registry": "https://registry.npmmirror.com"},
                log_dir=self.paths.raw_dir,
                label="workbuddy-harness-image-build",
                timeout_seconds=3600,
            )
            if build.returncode != 0:
                raise RuntimeError("failed to build the pinned WorkBuddy harness image")

        image_id_result = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", HARNESS_IMAGE],
            text=True,
            capture_output=True,
            check=True,
        )
        image_id = image_id_result.stdout.strip()
        destination = (
            self.paths.cache_dir
            / "workbuddy"
            / "harness-bind"
            / (self.config.harness.version or "2.1.187")
        )
        marker = destination / ".agent-eval-image.json"
        if marker.is_file() and (destination / "bin" / "claude").is_file():
            record = json.loads(marker.read_text(encoding="utf-8"))
            if record.get("image_id") == image_id:
                destination.chmod(0o755)
                shutil.copy2(marker, self.paths.raw_dir / "workbuddy-harness-delivery.json")
                return destination

        if destination.exists():
            shutil.rmtree(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        container_id = ""
        with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
            temporary_root = Path(temporary)
            try:
                created = subprocess.run(
                    [
                        "docker",
                        "create",
                        "--entrypoint",
                        "/bin/claude",
                        HARNESS_IMAGE,
                        "--version",
                    ],
                    text=True,
                    capture_output=True,
                    check=True,
                )
                container_id = created.stdout.strip()
                for directory in ("bin", "lib"):
                    subprocess.run(
                        ["docker", "cp", f"{container_id}:/{directory}", str(temporary_root)],
                        text=True,
                        capture_output=True,
                        check=True,
                    )
            finally:
                if container_id:
                    subprocess.run(
                        ["docker", "rm", "-f", container_id],
                        text=True,
                        capture_output=True,
                        check=False,
                    )
            shutil.move(str(temporary_root), destination)
        destination.chmod(0o755)

        record = {
            "source_image": HARNESS_IMAGE,
            "image_id": image_id,
            "target": "/opt/claude-code",
            "host_path": str(destination),
            "read_only": True,
            "delivery": "exact_image_filesystem_exported_to_bind_mount",
            "reason": "host Docker containerd snapshotter image-mount NAME_MAX failure",
        }
        marker.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        shutil.copy2(marker, self.paths.raw_dir / "workbuddy-harness-delivery.json")
        return destination

    def _configure_harness_bind_compatibility(self) -> None:
        """Invoke the mounted launcher directly across Harbor phase transitions."""

        path = self.source_root / "src" / "workbuddy_bench" / "agents" / "cc_agent.py"
        source = path.read_text(encoding="utf-8")
        needle = "f\"claude {' '.join(flags)} -- {escaped_instruction} \""
        replacement = (
            "f\"{self._mount_path.rstrip('/')}/bin/claude "
            "{' '.join(flags)} -- {escaped_instruction} \""
        )
        if needle in source:
            path.write_text(source.replace(needle, replacement, 1), encoding="utf-8")
            changed = True
        elif replacement in source:
            changed = False
        else:
            raise RuntimeError("WorkBuddy CcAgent launch command changed upstream")
        record = {
            "file": str(path),
            "changed": changed,
            "behavior": "invoke exact read-only mounted Claude Code launcher by absolute path",
            "reason": "Harbor phase transition does not preserve the setup-phase symlink on this host",
        }
        (self.paths.raw_dir / "workbuddy-harness-launch.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def _selected_task_dirs(self) -> list[Path]:
        available = sorted(path for path in self.dataset_dir.iterdir() if path.is_dir())
        by_name = {path.name: path for path in available}
        if self.config.benchmark.task_ids:
            missing = sorted(set(self.config.benchmark.task_ids) - set(by_name))
            if missing:
                raise RuntimeError(f"unknown WorkBuddy task IDs: {missing}")
            return [by_name[name] for name in self.config.benchmark.task_ids]
        if self.config.benchmark.limit:
            return available[: self.config.benchmark.limit]
        return available if self.config.run.mode == "full" else available[:1]

    def _configure_task_download_mirrors(self) -> None:
        """Change package transport only; task versions and verifier stay untouched."""

        records: list[dict[str, Any]] = []
        for task_dir in self._selected_task_dirs():
            dockerfile = task_dir / "environment" / "Dockerfile"
            if not dockerfile.is_file():
                continue
            original = dockerfile.read_text(encoding="utf-8")
            updated = original
            apt_marker = "ENV DEBIAN_FRONTEND=noninteractive\n\nRUN apt-get update"
            apt_replacement = (
                "ENV DEBIAN_FRONTEND=noninteractive\n\n"
                "# Transport-only mirror override for the evaluation host.\n"
                "RUN if [ -f /etc/apt/sources.list.d/debian.sources ]; then \\\n"
                "      sed -i \\\n"
                "        -e 's|http://deb.debian.org/debian-security|"
                "http://mirrors.aliyun.com/debian-security|g' \\\n"
                "        -e 's|http://deb.debian.org/debian|"
                "http://mirrors.aliyun.com/debian|g' \\\n"
                "        /etc/apt/sources.list.d/debian.sources; \\\n"
                "    fi\n\n"
                "RUN apt-get update"
            )
            if apt_marker in updated:
                updated = updated.replace(apt_marker, apt_replacement, 1)
            updated = updated.replace(
                "https://mirrors.aliyun.com/debian",
                "http://mirrors.aliyun.com/debian",
            )
            updated = updated.replace(
                "https://nodejs.org/dist/v${NODE_VERSION}/",
                "https://npmmirror.com/mirrors/node/v${NODE_VERSION}/",
            )
            if updated != original:
                dockerfile.write_text(updated, encoding="utf-8")
            records.append(
                {
                    "task_id": task_dir.name,
                    "dockerfile": str(dockerfile),
                    "transport_only": True,
                    "changed": updated != original,
                    "debian_mirror": "http://mirrors.aliyun.com/debian",
                    "node_mirror": "https://npmmirror.com/mirrors/node",
                    "original_sha256": hashlib.sha256(original.encode()).hexdigest(),
                    "effective_sha256": hashlib.sha256(updated.encode()).hexdigest(),
                }
            )
        (self.paths.raw_dir / "workbuddy-task-transport.json").write_text(
            json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def _native_job_dirs(self) -> list[Path]:
        if not self.native_dir.is_dir():
            return []
        return sorted(
            path
            for path in self.native_dir.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        )

    def _write_current_native_run(self, job_dirs: list[Path]) -> None:
        trials = sorted(
            result_path for job_dir in job_dirs for result_path in job_dir.glob("*/result.json")
        )
        record = {
            "recorded_at": datetime.now(UTC).isoformat(),
            "job_dirs": [str(path) for path in job_dirs],
            "trial_results": [str(path) for path in trials],
        }
        (self.paths.raw_dir / "workbuddy-current-run.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def _current_trial_results(self) -> list[Path]:
        record_path = self.paths.raw_dir / "workbuddy-current-run.json"
        if record_path.is_file():
            record = json.loads(record_path.read_text(encoding="utf-8"))
            return [
                path
                for raw_path in record.get("trial_results") or []
                if (path := Path(raw_path)).is_file()
            ]
        job_dirs = self._native_job_dirs()
        if not job_dirs:
            return []
        latest = max(job_dirs, key=lambda path: path.stat().st_mtime)
        return sorted(latest.glob("*/result.json"))

    def doctor(self) -> dict[str, Any]:
        report = basic_doctor(
            self,
            commands=["git", "docker", "uv", "python3", "node", "npm"],
            probe_anthropic=True,
        )
        required = [
            "scripts/run.sh",
            "scripts/dataset/fetch-dataset.sh",
            "src/workbuddy_bench/agents/cc_agent.py",
            "configs/harnesses/claude-code/versions/2.1.187.yaml",
            f"configs/bench/wb-bench-{self.subset}-v1.0.yaml",
        ]
        missing = [item for item in required if not (self.source_root / item).exists()]
        report["required_files"] = {item: item not in missing for item in required}
        report["errors"].extend(f"missing source file: {item}" for item in missing)
        invariants = {
            "claude_code_family": self.config.harness.family == "claude_code",
            "official_implementation": self.config.harness.implementation
            == "workbuddy_native_claude_code",
            "reasoning_max": self.config.model.reasoning_effort == "max",
            "supported_mode": self.config.run.mode in {"smoke", "full"},
            "valid_subset": self.subset in SUBSETS,
            "official_full_attempts": self.config.run.mode != "full"
            or int(self.config.benchmark.settings.get("n_attempts", 1)) == 3,
        }
        report["alignment_invariants"] = invariants
        report["errors"].extend(
            f"alignment invariant failed: {key}" for key, ok in invariants.items() if not ok
        )
        report["ok"] = not report["errors"]
        return report

    def run(self) -> dict[str, Any]:
        harbor_source = self._ensure_harbor_source()
        self._override_harbor_source(harbor_source)
        self._configure_npm_mirror()
        dependency_env = {
            "UV_INDEX_URL": "https://pypi.tuna.tsinghua.edu.cn/simple",
            "UV_CONCURRENT_DOWNLOADS": "4",
        }
        sync = run_command(
            ["uv", "sync"],
            cwd=self.source_root,
            env=dependency_env,
            log_dir=self.paths.raw_dir,
            label="workbuddy-sync",
            timeout_seconds=3600,
        )
        if sync.returncode != 0:
            return {"ok": False, "phase": "sync", "returncode": sync.returncode}

        if not self.dataset_dir.is_dir():
            download_env = {
                "WB_BENCH_HF_ENDPOINT": os.environ.get("HF_ENDPOINT", "https://huggingface.co")
            }
            download = run_command(
                ["bash", "scripts/dataset/fetch-dataset.sh", self.subset],
                cwd=self.source_root,
                env=download_env,
                log_dir=self.paths.raw_dir,
                label="workbuddy-download",
                timeout_seconds=7200,
            )
            if download.returncode != 0:
                return {"ok": False, "phase": "download", "returncode": download.returncode}

        self._configure_task_download_mirrors()
        harness_bind_root = self._ensure_harness_bind_root()
        self._configure_harness_bind_compatibility()
        self._write_configs(harness_bind_root=harness_bind_root)
        env = claude_code_env(self.config.model)
        env.update(
            {
                "DEEPSEEK_ANTHROPIC_BASE_URL": self.config.model.anthropic_base_url,
                "DEEPSEEK_API_KEY": os.environ[self.config.model.api_key_env],
                "AUTO_BUILD_HARNESS_MOUNT": "1",
                "SHARDS": "1",
                "SHARD_CONCURRENCY": str(self.config.execution.concurrency),
                "PYTHONUNBUFFERED": "1",
            }
        )
        write_claude_env_audit(self.config.model, self.paths.raw_dir / "claude-code-env.json")
        before_job_dirs = {path.resolve() for path in self._native_job_dirs()}
        result = run_command(
            ["uv", "run", "./scripts/run.sh", "--job", self.job_slug],
            cwd=self.source_root,
            env=env,
            log_dir=self.paths.raw_dir,
            label="workbuddy-run",
            timeout_seconds=self.config.harness.timeout_seconds,
        )
        job_dirs = [
            path for path in self._native_job_dirs() if path.resolve() not in before_job_dirs
        ]
        if not job_dirs and self._native_job_dirs():
            job_dirs = [max(self._native_job_dirs(), key=lambda path: path.stat().st_mtime)]
        self._write_current_native_run(job_dirs)
        trials = self._current_trial_results()
        expected_tasks = len(self._selected_task_dirs())
        expected_trials = expected_tasks * int(self.config.benchmark.settings.get("n_attempts", 1))
        checks = {
            "run_exit": result.returncode == 0,
            "trial_count": len(trials) == expected_trials,
            "all_have_reward": all(
                (
                    (json.loads(path.read_text()).get("verifier_result") or {}).get("rewards") or {}
                ).get("reward")
                is not None
                for path in trials
            ),
            "all_have_claude_stream": all(
                (path.parent / "agent" / "cc-output.txt").exists() for path in trials
            ),
            "all_have_atif": all(
                (path.parent / "agent" / "trajectory.json").exists() for path in trials
            ),
            "effort_env": env.get("CLAUDE_CODE_EFFORT_LEVEL") == "max",
        }
        return {
            "ok": all(checks.values()),
            "checks": checks,
            "trial_count": len(trials),
            "native_result": str(self.native_dir),
        }

    def normalize(self) -> list[TrajectoryDocument]:
        documents: list[TrajectoryDocument] = []
        for result_path in self._current_trial_results():
            trial_dir = result_path.parent
            result = json.loads(result_path.read_text(encoding="utf-8"))
            task_id = trial_dir.name.split("__", 1)[0]
            instruction_path = self.dataset_dir / task_id / "instruction.md"
            events = [
                TrajectoryEvent(
                    seq=0,
                    type="user",
                    role="user",
                    content=instruction_path.read_text(encoding="utf-8")
                    if instruction_path.exists()
                    else "",
                )
            ]
            stream_path = trial_dir / "agent" / "cc-output.txt"
            stream_metadata: dict[str, Any] = {}
            if stream_path.exists():
                stream_events, stream_metadata = events_from_claude_stream(stream_path)
                for event in stream_events:
                    event.seq = len(events)
                    events.append(event)
            rewards = (result.get("verifier_result") or {}).get("rewards") or {}
            reward = rewards.get("reward")
            events.append(
                TrajectoryEvent(
                    seq=len(events),
                    type="score",
                    content={"reward": reward, "all_rewards": rewards},
                )
            )
            documents.append(
                TrajectoryDocument(
                    trajectory_id=f"{self.paths.run_id}:{trial_dir.name}",
                    run_id=self.paths.run_id,
                    benchmark="workbuddy",
                    task_id=trial_dir.name,
                    model=self.config.model.name,
                    harness_family=self.config.harness.family,
                    harness_implementation=self.config.harness.implementation,
                    status="completed" if reward is not None else "failed",
                    score=float(reward) if isinstance(reward, (int, float)) else None,
                    events=events,
                    raw_artifacts=[
                        str(result_path),
                        str(stream_path),
                        str(trial_dir / "agent" / "trajectory.json"),
                    ],
                    metadata={
                        "subset": self.subset,
                        "native_task_id": task_id,
                        "official_metric": "reward",
                        "stream": stream_metadata,
                    },
                )
            )
        return documents
