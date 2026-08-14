from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from ..process import run_command
from ..trajectory.schema import TrajectoryDocument, TrajectoryEvent
from .base import BenchmarkAdapter
from .common import basic_doctor

PUBLIC_DOMAINS = ["sales", "marketing", "operations", "support", "finance", "hr"]


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return value


def _tool_call(value: Any) -> tuple[str | None, str | None, Any] | None:
    value = _plain(value)
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, dict):
        return None
    function = value.get("function")
    if not isinstance(function, dict):
        function = {}
    return (
        value.get("id"),
        function.get("name") or value.get("name"),
        function.get("arguments") if "arguments" in function else value.get("arguments"),
    )


class AutomationBenchAdapter(BenchmarkAdapter):
    name = "automationbench"

    @property
    def export_path(self) -> Path:
        return self.paths.raw_dir / "automationbench-results.json"

    @property
    def uv_index(self) -> str:
        return str(
            self.config.benchmark.settings.get(
                "uv_index", "https://pypi.tuna.tsinghua.edu.cn/simple"
            )
        )

    def alignment_contract(self) -> dict[str, Any]:
        expected_count = 1 if self.config.run.mode == "smoke" else 600
        return {
            "schema": "agent-eval.alignment.v1",
            "benchmark": "AutomationBench",
            "claim": (
                "Evaluated on the 600-task public subset, following the official GitHub "
                "setup in all other respects."
                if self.config.run.mode == "full"
                else "Smoke test of the official public GitHub execution path."
            ),
            "comparable_scope": "public GitHub task set; not the private held-out leaderboard",
            "official_harness": True,
            "official_environment": True,
            "official_verifier": True,
            "preserved": [
                "automationbench.scripts.eval entrypoint",
                "Verifiers StatefulToolEnv agent loop",
                "api toolset",
                "50 model-response step cap",
                "native world-state assertions",
                "task_completed_correctly as headline pass-rate metric",
            ],
            "requested_deviations": [
                "model=deepseek-v4-flash",
                "reasoning_effort=max",
                "DeepSeek OpenAI-compatible endpoint",
                "Python package mirror changes dependency transport only; uv.lock remains locked",
            ],
            "expected_task_count": expected_count,
            "domains": PUBLIC_DOMAINS,
        }

    def _source_is_pristine(self) -> bool:
        result = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=self.source_root,
            text=True,
            capture_output=True,
            check=False,
        )
        return result.returncode == 0 and not result.stdout.strip()

    def doctor(self) -> dict[str, Any]:
        report = basic_doctor(
            self,
            commands=["git", "uv", "python3"],
            probe_openai=True,
        )
        required = [
            "pyproject.toml",
            "automationbench/runner.py",
            "automationbench/scripts/eval.py",
        ]
        missing = [item for item in required if not (self.source_root / item).exists()]
        report["required_files"] = {item: item not in missing for item in required}
        report["errors"].extend(f"missing source file: {item}" for item in missing)
        settings = self.config.benchmark.settings
        invariants = {
            "split_public": self.config.benchmark.split == "public",
            "toolset_api": settings.get("toolset", "api") == "api",
            "max_steps_50": int(settings.get("max_steps", 50)) == 50,
            "domains_exact": settings.get("domains", PUBLIC_DOMAINS) == PUBLIC_DOMAINS,
            "reasoning_max": self.config.model.reasoning_effort == "max",
            "native_harness": self.config.harness.implementation
            == "automationbench_verifiers_native",
            "source_pristine": self._source_is_pristine(),
            "locked_dependency_transport": bool(self.uv_index),
        }
        report["alignment_invariants"] = invariants
        report["errors"].extend(
            f"alignment invariant failed: {key}" for key, ok in invariants.items() if not ok
        )
        report["ok"] = not report["errors"]
        return report

    def _native_result(self, *, resumed: bool) -> dict[str, Any]:
        data = json.loads(self.export_path.read_text(encoding="utf-8"))
        expected = self.config.benchmark.limit or 1
        if self.config.run.mode != "smoke":
            expected = 600
        actual = int(data.get("meta", {}).get("total_tasks", 0))
        meta = data.get("meta", {})
        summary = data.get("summary", {})
        checks = {
            "task_count": actual == expected,
            "toolset": meta.get("toolset") == "api",
            "domains": meta.get("domains") == PUBLIC_DOMAINS,
            "reasoning_effort": meta.get("reasoning_effort") == "max",
            "max_steps": int(meta.get("max_steps", 0)) == 50,
            "model": meta.get("model") == self.config.model.name,
            "benchmark_version": meta.get("benchmark_version") == "1.0.6",
            "no_aborted_tasks": not (summary.get("aborted_tasks") or []),
            "no_task_errors": int(summary.get("tasks_with_errors") or 0) == 0,
            "no_empty_responses": int(summary.get("tasks_with_empty_responses") or 0) == 0,
            "no_zero_output_tasks": int(summary.get("tasks_with_zero_output") or 0) == 0,
            "source_pristine": self._source_is_pristine(),
        }
        return {
            "ok": all(checks.values()),
            "returncode": 0,
            "checks": checks,
            "task_count": actual,
            "summary": summary,
            "native_result": str(self.export_path),
            "resumed_from_native_result": resumed,
        }

    def run(self) -> dict[str, Any]:
        if self.config.execution.resume and self.export_path.exists():
            existing = self._native_result(resumed=True)
            if existing["ok"]:
                return existing
        transport = {
            "uv_index": self.uv_index,
            "lock_mode": "uv export --locked followed by uv pip sync",
            "source_mutation_allowed": False,
        }
        (self.paths.raw_dir / "automationbench-transport.json").write_text(
            json.dumps(transport, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        requirements_path = self.paths.raw_dir / "automationbench-requirements.txt"
        export = run_command(
            [
                "uv",
                "export",
                "--locked",
                "--no-dev",
                "--no-hashes",
                "--output-file",
                str(requirements_path),
            ],
            cwd=self.source_root,
            env=None,
            log_dir=self.paths.raw_dir,
            label="automationbench-lock-export",
            timeout_seconds=1800,
        )
        if export.returncode != 0:
            return {"ok": False, "phase": "lock_export", "returncode": export.returncode}
        venv = run_command(
            ["uv", "venv", "--python", "3.13", "--clear", ".venv"],
            cwd=self.source_root,
            env=None,
            log_dir=self.paths.raw_dir,
            label="automationbench-venv",
            timeout_seconds=300,
        )
        if venv.returncode != 0:
            return {"ok": False, "phase": "venv", "returncode": venv.returncode}
        sync = run_command(
            [
                "uv",
                "pip",
                "sync",
                "--python",
                str(self.source_root / ".venv" / "bin" / "python"),
                str(requirements_path),
            ],
            cwd=self.source_root,
            env={"UV_INDEX_URL": self.uv_index},
            log_dir=self.paths.raw_dir,
            label="automationbench-sync",
            timeout_seconds=1800,
        )
        if sync.returncode != 0:
            return {"ok": False, "phase": "sync", "returncode": sync.returncode}
        if not self._source_is_pristine():
            return {"ok": False, "phase": "source_mutated_by_sync"}
        env = {
            "OPENAI_API_KEY": os.environ[self.config.model.api_key_env],
            "PYTHONUNBUFFERED": "1",
        }
        command = [
            str(self.source_root / ".venv" / "bin" / "auto-bench"),
            "--model",
            self.config.model.name,
            "--base-url",
            self.config.model.openai_base_url,
            "--api-key-var",
            "OPENAI_API_KEY",
            "--api",
            "chat_completions",
            "--domains",
            ",".join(PUBLIC_DOMAINS),
            "--toolset",
            "api",
            "--max-steps",
            "50",
            "--max-concurrent",
            str(self.config.execution.concurrency),
            "--reasoning-effort",
            "max",
            "--export-json",
            str(self.export_path),
        ]
        if self.config.execution.retries > 0:
            command.extend(
                ["--ensure-complete", "--ensure-rounds", str(self.config.execution.retries)]
            )
        else:
            command.append("--no-ensure-complete")
        if self.config.run.mode == "smoke":
            command.extend(["--num-examples", str(self.config.benchmark.limit or 1)])
        result = run_command(
            command,
            cwd=self.source_root,
            env=env,
            log_dir=self.paths.raw_dir,
            label="automationbench-run",
            timeout_seconds=self.config.harness.timeout_seconds,
        )
        if result.returncode != 0 or not self.export_path.exists():
            return {"ok": False, "phase": "run", "returncode": result.returncode}
        return self._native_result(resumed=False)

    def normalize(self) -> list[TrajectoryDocument]:
        data = json.loads(self.export_path.read_text(encoding="utf-8"))
        documents: list[TrajectoryDocument] = []
        for task in data.get("tasks", []):
            task_id = str(task.get("name") or task.get("id"))
            events: list[TrajectoryEvent] = []
            calls_by_id: dict[str, str | None] = {}
            result_ids: set[str] = set()
            for message in task.get("messages") or []:
                message = _plain(message)
                if not isinstance(message, dict):
                    continue
                role = message.get("role")
                content = message.get("content")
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
                if role in {"system", "user", "assistant"} and content not in (None, ""):
                    events.append(
                        TrajectoryEvent(
                            seq=len(events),
                            type=role,
                            role=role,
                            content=content,
                            model=self.config.model.name if role == "assistant" else None,
                            reasoning_effort="max" if role == "assistant" else None,
                        )
                    )
                for call in message.get("tool_calls") or []:
                    parsed_call = _tool_call(call)
                    if parsed_call is None:
                        continue
                    call_id, tool_name, arguments = parsed_call
                    if call_id:
                        calls_by_id[str(call_id)] = tool_name
                    events.append(
                        TrajectoryEvent(
                            seq=len(events),
                            type="tool_call",
                            role="assistant",
                            call_id=call_id,
                            tool_name=tool_name,
                            content=arguments,
                        )
                    )
                if role == "tool":
                    call_id = message.get("tool_call_id")
                    if call_id:
                        result_ids.add(str(call_id))
                    events.append(
                        TrajectoryEvent(
                            seq=len(events),
                            type="tool_result",
                            role="tool",
                            call_id=call_id,
                            tool_name=message.get("name"),
                            content=content,
                        )
                    )
            synthetic_results = sorted(set(calls_by_id) - result_ids)
            for call_id in synthetic_results:
                events.append(
                    TrajectoryEvent(
                        seq=len(events),
                        type="tool_result",
                        role="tool",
                        call_id=call_id,
                        tool_name=calls_by_id[call_id],
                        status="not_executed",
                        content={
                            "error": "not_executed",
                            "reason": "native trajectory ended before this tool call was executed",
                        },
                    )
                )
            events.append(
                TrajectoryEvent(
                    seq=len(events),
                    type="score",
                    content={
                        "score": task.get("score"),
                        "passed": task.get("passed"),
                        "assertion_results": task.get("assertion_results"),
                    },
                )
            )
            documents.append(
                TrajectoryDocument(
                    trajectory_id=f"{self.paths.run_id}:{task_id}",
                    run_id=self.paths.run_id,
                    benchmark="automationbench",
                    task_id=task_id.replace("/", "_"),
                    model=self.config.model.name,
                    harness_family=self.config.harness.family,
                    harness_implementation=self.config.harness.implementation,
                    status="passed" if task.get("passed") else "failed",
                    score=float(task.get("score", 0.0)),
                    events=events,
                    raw_artifacts=[str(self.export_path)],
                    metadata={
                        "native_task_name": task_id,
                        "official_metric": "task_completed_correctly",
                        "reasoning_tokens": task.get("reasoning_tokens"),
                        "input_tokens": task.get("input_tokens"),
                        "output_tokens": task.get("output_tokens"),
                        "synthetic_not_executed_tool_results": synthetic_results,
                    },
                )
            )
        return documents
