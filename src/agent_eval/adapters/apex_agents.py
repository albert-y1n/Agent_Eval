from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from ..claude_code import MCP_ONLY_DENIED_TOOLS, ensure_host_cli
from ..deepseek import claude_code_env, write_claude_env_audit
from ..process import run_command
from ..trajectory.schema import TrajectoryDocument, TrajectoryEvent
from .base import BenchmarkAdapter
from .common import basic_doctor


class ApexAgentsAdapter(BenchmarkAdapter):
    name = "apex_agents"

    @property
    def training_allowed(self) -> bool:
        return False

    @property
    def native_dir(self) -> Path:
        return self.paths.raw_dir / "apex-native"

    @property
    def environment_image(self) -> str:
        return str(
            self.config.benchmark.settings.get(
                "environment_image", "agent-eval-archipelago-environment:0cb5c476"
            )
        )

    @property
    def dataset_revision(self) -> str:
        return str(self.config.benchmark.settings.get("dataset_revision", "main"))

    @property
    def hf_endpoint(self) -> str:
        return str(self.config.benchmark.settings.get("hf_endpoint", "https://huggingface.co"))

    def alignment_contract(self) -> dict[str, Any]:
        retain_snapshots = bool(
            self.config.benchmark.settings.get("retain_snapshots_after_grading", True)
        )
        return {
            "schema": "agent-eval.alignment.v1",
            "benchmark": "APEX-Agents",
            "claim": (
                "Claude Code connects to the official Archipelago MCP gateway; world population, "
                "final snapshot capture, rubric construction, grading code, and scoring remain native."
            ),
            "official_harness": False,
            "official_environment": True,
            "official_verifier": True,
            "preserved": [
                "mercor/apex-agents tasks, rubrics, worlds, and task overlays",
                "official Archipelago environment image and all published MCP servers",
                "fresh environment container per task",
                "official final snapshot endpoint",
                "official grading runner, output_llm verifier, and scoring config",
                "480-task full public set",
            ],
            "requested_deviations": [
                "Claude Code replaces Archipelago's loop/react_toolbelt agent",
                "generation model=deepseek-v4-flash with effort=max",
                "judge model=deepseek-v4-flash with effort=max rather than the example Gemini judge",
                "DeepSeek grading omits the unsupported response_format transport field; official JSON prompts, parsing, rubrics, and scoring are unchanged",
                "package download mirrors change transport only, not pinned dependencies",
                "Hugging Face mirror changes transport only; the resolved dataset commit is pinned",
                (
                    "snapshot bytes are discarded only after official grading; SHA-256, byte size, dataset revision/path, grades, and trajectories are retained"
                    if not retain_snapshots
                    else "smoke snapshots are retained for direct inspection"
                ),
            ],
            "training_allowed": False,
            "training_restriction": (
                "APEX-Agents is evaluation-only; trajectories must not be exported for training, "
                "fine-tuning, or parameter fitting."
            ),
            "comparable_scope": "official environment/grader with a controlled replacement agent harness",
            "expected_task_count": 1 if self.config.run.mode == "smoke" else 480,
            "retain_snapshots_after_grading": retain_snapshots,
        }

    def _ensure_environment_image(self) -> tuple[bool, dict[str, Any]]:
        self._configure_environment_transport()
        inspect = run_command(
            ["docker", "image", "inspect", self.environment_image],
            cwd=self.source_root,
            env=None,
            log_dir=self.paths.raw_dir,
            label="apex-environment-image-inspect",
            timeout_seconds=120,
        )
        if inspect.returncode == 0:
            return True, {"image": self.environment_image, "built": False}
        build = run_command(
            [
                "docker",
                "build",
                "-t",
                self.environment_image,
                "-f",
                "environment/Dockerfile",
                ".",
            ],
            cwd=self.source_root,
            env=None,
            log_dir=self.paths.raw_dir,
            label="apex-environment-image-build",
            timeout_seconds=14400,
        )
        return build.returncode == 0, {
            "image": self.environment_image,
            "built": build.returncode == 0,
            "returncode": build.returncode,
        }

    def _configure_environment_transport(self) -> None:
        dockerfile = self.source_root / "environment" / "Dockerfile"
        original = dockerfile.read_text(encoding="utf-8")
        marker = "ENV DEBIAN_FRONTEND=noninteractive\n"
        replacement = (
            marker
            + "ENV PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \\\n"
            + "    UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \\\n"
            + "    npm_config_registry=https://registry.npmmirror.com\n"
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
        (self.paths.raw_dir / "apex-environment-transport.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def _sync_grading(self) -> bool:
        self._configure_grading_transport()
        result = run_command(
            ["uv", "sync", "--locked", "--python", "3.13"],
            cwd=self.source_root / "grading",
            env=None,
            log_dir=self.paths.raw_dir,
            label="apex-grading-sync",
            timeout_seconds=7200,
        )
        return result.returncode == 0

    def _configure_grading_transport(self) -> None:
        path = self.source_root / "grading" / "runner" / "utils" / "llm.py"
        original = path.read_text(encoding="utf-8")
        needle = '    if response_format:\n        kwargs["response_format"] = response_format\n'
        replacement = (
            '    if response_format and not model.startswith("deepseek/"):\n'
            '        kwargs["response_format"] = response_format\n'
        )
        if needle in original:
            updated = original.replace(needle, replacement, 1)
        elif replacement in original:
            updated = original
        else:
            raise RuntimeError("APEX grading response_format compatibility hook not found")
        if updated != original:
            path.write_text(updated, encoding="utf-8")
        record = {
            "path": str(path),
            "changed": updated != original,
            "scope": "transport-only",
            "model_prefix": "deepseek/",
            "omitted_parameter": "response_format",
            "preserved": [
                "official JSON output instructions",
                "official response parser and validation retries",
                "official rubric construction",
                "official scoring configuration",
            ],
            "original_sha256": hashlib.sha256(original.encode()).hexdigest(),
            "effective_sha256": hashlib.sha256(updated.encode()).hexdigest(),
        }
        (self.paths.raw_dir / "apex-grading-transport.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def doctor(self) -> dict[str, Any]:
        report = basic_doctor(
            self,
            commands=["git", "docker", "uv", "python3", "node", "npm"],
            probe_anthropic=True,
        )
        required = [
            "environment/Dockerfile",
            "environment/runner/main.py",
            "grading/runner/main.py",
            "examples/hugging_face_task/mcp_config_all_oss_servers.json",
            "examples/hugging_face_task/eval_configs.json",
            "examples/hugging_face_task/scoring_config.json",
        ]
        missing = [item for item in required if not (self.source_root / item).exists()]
        report["required_files"] = {item: item not in missing for item in required}
        report["errors"].extend(f"missing source file: {item}" for item in missing)
        image_ok, image = self._ensure_environment_image() if not report["errors"] else (False, {})
        report["environment_image"] = image
        if not image_ok:
            report["errors"].append("failed to prepare official Archipelago environment image")
        grading_ok = self._sync_grading() if not report["errors"] else False
        report["grading_environment"] = {"ok": grading_ok, "python": "3.13"}
        if not grading_ok:
            report["errors"].append(
                "failed to prepare the official Archipelago grading environment"
            )
        try:
            binary = ensure_host_cli(
                self.paths.cache_dir,
                self.paths.raw_dir,
                version=self.config.harness.version or "2.1.187",
            )
            cli_ok = binary.exists()
        except Exception as exc:  # noqa: BLE001 - diagnostic report
            cli_ok = False
            binary = Path("")
            report["claude_cli_error"] = f"{type(exc).__name__}: {exc}"
        report["claude_cli"] = {"ok": cli_ok, "path": str(binary) if cli_ok else None}
        if not cli_ok:
            report["errors"].append("pinned Claude Code CLI is unavailable")
        invariants = {
            "claude_code_family": self.config.harness.family == "claude_code",
            "controlled_mcp_implementation": self.config.harness.implementation
            == "agent_eval_apex_claude_mcp",
            "reasoning_max": self.config.model.reasoning_effort == "max",
            "public_split": self.config.benchmark.split == "public",
            "sft_disabled": not self.config.execution.export_sft,
            "mcp_only_policy": "Task" in MCP_ONLY_DENIED_TOOLS and "Bash" in MCP_ONLY_DENIED_TOOLS,
        }
        report["alignment_invariants"] = invariants
        report["errors"].extend(
            f"alignment invariant failed: {key}" for key, ok in invariants.items() if not ok
        )
        report["ok"] = not report["errors"]
        return report

    def run(self) -> dict[str, Any]:
        binary = ensure_host_cli(
            self.paths.cache_dir,
            self.paths.raw_dir,
            version=self.config.harness.version or "2.1.187",
        )
        env = claude_code_env(self.config.model)
        env.update(
            {
                "PYTHONPATH": str(self.paths.project_root / "src"),
                "HF_HOME": str(self.paths.cache_dir / "huggingface"),
                "HF_ENDPOINT": self.hf_endpoint,
                "HF_HUB_DISABLE_XET": "1",
                "DEEPSEEK_API_KEY": os.environ[self.config.model.api_key_env],
                "PYTHONUNBUFFERED": "1",
            }
        )
        if os.environ.get("HF_TOKEN"):
            env["HF_TOKEN"] = os.environ["HF_TOKEN"]
        write_claude_env_audit(self.config.model, self.paths.raw_dir / "claude-code-env.json")
        command = [
            "python3",
            "-m",
            "agent_eval.harnesses.apex_claude",
            "--source-root",
            str(self.source_root),
            "--run-dir",
            str(self.native_dir),
            "--cache-dir",
            str(self.paths.cache_dir / "huggingface"),
            "--dataset-revision",
            self.dataset_revision,
            "--environment-image",
            self.environment_image,
            "--claude-binary",
            str(binary),
            "--model",
            self.config.model.name,
            "--anthropic-base-url",
            self.config.model.anthropic_base_url,
            "--grading-model",
            f"deepseek/{self.config.model.name}",
            "--grading-api-base",
            self.config.model.openai_base_url,
            "--concurrency",
            str(self.config.execution.concurrency),
            "--retries",
            str(self.config.execution.retries),
            "--timeout-seconds",
            str(self.config.harness.timeout_seconds),
            "--max-turns",
            str(self.config.harness.max_turns or 100),
            "--task-cpus",
            str(self.config.benchmark.settings.get("task_cpus", "2")),
            "--task-memory",
            str(self.config.benchmark.settings.get("task_memory", "8g")),
        ]
        if not bool(self.config.benchmark.settings.get("retain_snapshots_after_grading", True)):
            command.append("--discard-snapshots-after-grading")
        if self.config.benchmark.limit:
            command.extend(["--limit", str(self.config.benchmark.limit)])
        for task_id in self.config.benchmark.task_ids:
            command.extend(["--task-id", task_id])
        result = run_command(
            command,
            cwd=self.paths.project_root,
            env=env,
            log_dir=self.paths.raw_dir,
            label="apex-run",
            timeout_seconds=self.config.harness.timeout_seconds
            * max(1, self.config.benchmark.limit or len(self.config.benchmark.task_ids) or 480),
        )
        summary_path = self.native_dir / "summary.json"
        summary = (
            json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        )
        expected = self.config.benchmark.limit or len(self.config.benchmark.task_ids) or 480
        dataset = summary.get("dataset") or {}
        task_results = summary.get("results") or []
        retain_snapshots = bool(
            self.config.benchmark.settings.get("retain_snapshots_after_grading", True)
        )
        checks = {
            "run_exit": result.returncode == 0,
            "task_count": int(summary.get("selected") or 0) == expected,
            "all_completed": int(summary.get("completed") or 0) == expected,
            "dataset_has_480_tasks": int(dataset.get("task_count") or 0) == 480,
            "dataset_revision_resolved": bool(dataset.get("resolved_revision")),
            "training_disabled": dataset.get("training_allowed") is False,
            "reasoning_effort": env.get("CLAUDE_CODE_EFFORT_LEVEL") == "max",
            "mcp_only": len(task_results) == expected
            and all(result.get("mcp_only") is True for result in task_results),
            "snapshot_policy": len(task_results) == expected
            and all(
                result.get("snapshots_retained") is retain_snapshots for result in task_results
            ),
        }
        return {
            "ok": all(checks.values()),
            "checks": checks,
            "task_count": summary.get("selected"),
            "completed": summary.get("completed"),
            "mean_final_score": summary.get("mean_final_score"),
            "dataset": dataset,
            "native_result": str(self.native_dir),
        }

    def normalize(self) -> list[TrajectoryDocument]:
        documents: list[TrajectoryDocument] = []
        task_root = self.native_dir / "tasks"
        if not task_root.is_dir():
            return documents
        for directory in sorted(path for path in task_root.iterdir() if path.is_dir()):
            status_path = directory / "status.json"
            trajectory_path = directory / "trajectory.json"
            if not status_path.exists() or not trajectory_path.exists():
                continue
            status = json.loads(status_path.read_text(encoding="utf-8"))
            trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
            events: list[TrajectoryEvent] = []
            pending: dict[str, str] = {}
            for message in trajectory.get("messages") or []:
                if not isinstance(message, dict):
                    continue
                role = message.get("role")
                reasoning = message.get("reasoning_content") or message.get("reasoning")
                if reasoning:
                    events.append(
                        TrajectoryEvent(
                            seq=len(events),
                            type="reasoning",
                            role="assistant",
                            content=reasoning,
                            reasoning_effort="max",
                        )
                    )
                if role in {"system", "user", "assistant"} and message.get("content") not in {
                    None,
                    "",
                }:
                    events.append(
                        TrajectoryEvent(
                            seq=len(events),
                            type=role,
                            role=role,
                            content=message.get("content"),
                            model=self.config.model.name if role == "assistant" else None,
                            reasoning_effort="max" if role == "assistant" else None,
                        )
                    )
                for call in message.get("tool_calls") or []:
                    function = call.get("function") or {}
                    call_id = str(call.get("id") or "")
                    tool_name = str(function.get("name") or "")
                    pending[call_id] = tool_name
                    events.append(
                        TrajectoryEvent(
                            seq=len(events),
                            type="tool_call",
                            role="assistant",
                            call_id=call_id,
                            tool_name=tool_name,
                            content=function.get("arguments"),
                        )
                    )
                if role == "tool":
                    call_id = str(message.get("tool_call_id") or "")
                    events.append(
                        TrajectoryEvent(
                            seq=len(events),
                            type="tool_result",
                            role="tool",
                            call_id=call_id,
                            tool_name=message.get("name") or pending.get(call_id),
                            content=message.get("content"),
                        )
                    )
            grades_path = directory / "grades.json"
            grades = (
                json.loads(grades_path.read_text(encoding="utf-8")) if grades_path.exists() else {}
            )
            score = (grades.get("scoring_results") or {}).get("final_score")
            events.append(
                TrajectoryEvent(
                    seq=len(events),
                    type="score",
                    content={
                        "final_score": score,
                        "verifier_results": grades.get("verifier_results"),
                    },
                )
            )
            task_id = str(status.get("task_id") or directory.name)
            status_artifacts = status.get("artifacts") or {}
            raw_artifacts = [
                str(Path(path))
                for path in status_artifacts.values()
                if isinstance(path, str) and path
            ]
            documents.append(
                TrajectoryDocument(
                    trajectory_id=f"{self.paths.run_id}:{task_id}",
                    run_id=self.paths.run_id,
                    benchmark="apex_agents",
                    task_id=task_id,
                    model=self.config.model.name,
                    harness_family=self.config.harness.family,
                    harness_implementation=self.config.harness.implementation,
                    training_allowed=False,
                    training_restriction=(
                        "APEX-Agents is evaluation-only and forbids training, fine-tuning, "
                        "or parameter fitting."
                    ),
                    status=str(status.get("status") or "unknown"),
                    score=float(score) if isinstance(score, (int, float)) else None,
                    events=events,
                    raw_artifacts=[str(status_path), *raw_artifacts],
                    metadata={
                        "world_id": status.get("world_id"),
                        "domain": status.get("domain"),
                        "official_metric": "final_score",
                        "training_allowed": False,
                    },
                )
            )
        return documents
