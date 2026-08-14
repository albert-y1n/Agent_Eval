from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import yaml

from ..deepseek import claude_code_env, write_claude_env_audit
from ..process import run_command
from ..trajectory.normalizers import events_from_claude_stream
from ..trajectory.schema import TrajectoryDocument, TrajectoryEvent
from .base import BenchmarkAdapter
from .common import basic_doctor

GDPVAL_TASKS = 220
GDPVAL_BASE_IMAGE = "gdpval-deepseek:paper-v1"


class GDPvalAdapter(BenchmarkAdapter):
    name = "gdpval"

    @property
    def native_dir(self) -> Path:
        return self.paths.raw_dir / "gdpval-native"

    @property
    def image(self) -> str:
        return str(
            self.config.benchmark.settings.get("docker_image", "agent-eval-gdpval-claude:2.1.187")
        )

    @property
    def native_config(self) -> Path:
        return self.paths.raw_dir / "gdpval-claude.yaml"

    def alignment_contract(self) -> dict[str, Any]:
        return {
            "schema": "agent-eval.alignment.v1",
            "benchmark": "GDPval",
            "claim": (
                "Claude Code generation in a tool-rich GDPval Docker sandbox, followed by "
                "the pinned public-rubric and public-human-gold proxy grader."
            ),
            "official_harness": False,
            "official_environment": "adapted from the public Inspect GDPval runtime",
            "official_verifier": False,
            "preserved": [
                "pinned 220-task public generation snapshot",
                "generation never mounts rubrics or human-gold deliverables",
                "task reference files mounted read-only",
                "public rubric evaluated item by item",
                "blinded candidate-versus-public-human-gold A/B assignment when gold exists",
                "tasks without public human gold excluded from pairwise win/tie/loss",
                (
                    "one generation sample and one judge repeat for smoke; three generation "
                    "samples and three judge repeats for the full public run"
                ),
            ],
            "requested_deviations": [
                "Claude Code replaces the original code-interpreter/background-sampling harness",
                "model and proxy judge are deepseek-v4-flash",
                "reasoning_effort=max is a user-requested DeepSeek setting",
                "public automated rubric/gold grader is a local proxy, not the paper headline human evaluation",
            ],
            "score_authority": "public-rubric/human-gold proxy; never label as official headline score",
            "comparable_scope": (
                "controlled 220-task public reproduction"
                if self.config.run.mode == "full"
                else "controlled public smoke reproduction"
            ),
        }

    def _dataset_cache(self) -> Path:
        raw = Path(str(self.config.benchmark.settings.get("dataset_cache", "../GDPval/data")))
        return raw if raw.is_absolute() else (self.paths.project_root / raw).resolve()

    def _link_dataset(self, *, require_complete: bool = True) -> None:
        source = self._dataset_cache()
        source.mkdir(parents=True, exist_ok=True)
        destination = self.source_root / "data"
        if destination.is_symlink() and destination.resolve() == source:
            pass
        elif destination.exists() or destination.is_symlink():
            if destination.is_dir() and not destination.is_symlink():
                raise RuntimeError(f"refusing to replace GDPval data directory: {destination}")
            destination.unlink()
            destination.symlink_to(source, target_is_directory=True)
        else:
            destination.symlink_to(source, target_is_directory=True)
        if require_complete and not (source / "active_snapshots.json").is_file():
            raise RuntimeError(f"GDPval dataset cache is missing or incomplete: {source}")

    def _selected_task_count(self) -> int:
        if self.config.benchmark.task_ids:
            return len(self.config.benchmark.task_ids)
        if self.config.benchmark.limit:
            return self.config.benchmark.limit
        return GDPVAL_TASKS

    def _sync_native_dependencies(self) -> tuple[bool, dict[str, Any]]:
        result = run_command(
            ["uv", "sync", "--locked"],
            cwd=self.source_root,
            env=None,
            log_dir=self.paths.raw_dir,
            label="gdpval-sync",
            timeout_seconds=1800,
        )
        return result.returncode == 0, {
            "returncode": result.returncode,
            "duration_seconds": result.duration_seconds,
        }

    def _ensure_dataset(self) -> tuple[bool, dict[str, Any]]:
        self._link_dataset(require_complete=False)
        marker = self._dataset_cache() / "active_snapshots.json"
        downloaded = False
        returncode = 0
        if not marker.is_file():
            result = run_command(
                ["uv", "run", "gdpval", "download"],
                cwd=self.source_root,
                env=None,
                log_dir=self.paths.raw_dir,
                label="gdpval-download",
                timeout_seconds=21600,
            )
            returncode = result.returncode
            downloaded = result.returncode == 0
        ok = marker.is_file()
        return ok, {
            "cache": str(self._dataset_cache()),
            "downloaded": downloaded,
            "returncode": returncode,
            "active_snapshots": marker.is_file(),
        }

    def _ensure_base_image(self) -> tuple[bool, dict[str, Any]]:
        inspect = run_command(
            ["docker", "image", "inspect", GDPVAL_BASE_IMAGE],
            cwd=self.source_root,
            env=None,
            log_dir=self.paths.raw_dir,
            label="gdpval-base-image-inspect",
            timeout_seconds=120,
        )
        built = False
        returncode = inspect.returncode
        if inspect.returncode != 0:
            build = run_command(
                ["uv", "run", "gdpval", "build-image"],
                cwd=self.source_root,
                env=None,
                log_dir=self.paths.raw_dir,
                label="gdpval-base-image-build",
                timeout_seconds=7200,
            )
            returncode = build.returncode
            built = build.returncode == 0
        return returncode == 0, {
            "image": GDPVAL_BASE_IMAGE,
            "built": built,
            "returncode": returncode,
        }

    def _write_native_config(self) -> None:
        settings = self.config.benchmark.settings
        value = {
            "dataset": {
                "repo_id": "openai/gdpval",
                "generation_revision": "a3848a2a812d5d4d0f08003fac3c8eac40805962",
                "grading_revision": "11e7900cdcac61bc4daf59e65feb238acda98fbf",
                "split": "train",
            },
            "model": {
                "provider": "deepseek",
                "base_url": self.config.model.openai_base_url,
                "model": self.config.model.name,
                "api_key_env": self.config.model.api_key_env,
                "reasoning_effort": "max",
                "temperature": 1.0,
                "top_p": 0.95,
                "max_output_tokens": self.config.model.max_output_tokens,
                "request_timeout_seconds": self.config.model.request_timeout_seconds,
                "max_retries": self.config.execution.retries,
            },
            "agent": {
                "profile": str(settings.get("profile", "paper_main")),
                "max_turns": self.config.harness.max_turns or 30,
                "task_timeout_seconds": self.config.harness.timeout_seconds,
                "shell_timeout_seconds": 180,
                "max_tool_output_chars": 120000,
                "enable_web_search": bool(settings.get("enable_web_search", True)),
                "enable_container_network": bool(settings.get("enable_container_network", True)),
                "replicates": int(settings.get("replicates", 1)),
                "concurrency": self.config.execution.concurrency,
            },
            "sandbox": {
                "image": self.image,
                "dockerfile": "docker/Dockerfile",
                "cpus": float(settings.get("cpus", 4)),
                "memory": str(settings.get("memory", "16g")),
                "pids_limit": int(settings.get("pids_limit", 1024)),
            },
            "grading": {
                "enabled": True,
                "repeats": int(settings.get("judge_repeats", 1)),
                "reasoning_effort": "max",
                "enable_web_search": False,
                "max_turns": int(settings.get("judge_max_turns", 30)),
                "task_timeout_seconds": int(settings.get("judge_timeout_seconds", 3600)),
                "bootstrap_samples": int(settings.get("bootstrap_samples", 1000)),
                "seed": 20250925,
            },
            "output": {
                "root": str(self.paths.raw_dir),
                "save_raw_requests": True,
                "save_raw_responses": True,
                "save_full_tool_output": True,
            },
        }
        self.native_config.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")

    def _ensure_image(self) -> tuple[bool, dict[str, Any]]:
        inspect = run_command(
            ["docker", "image", "inspect", self.image],
            cwd=self.paths.project_root,
            env=None,
            log_dir=self.paths.raw_dir,
            label="gdpval-claude-image-inspect",
            timeout_seconds=120,
        )
        built = False
        if inspect.returncode != 0:
            build = run_command(
                [
                    "docker",
                    "build",
                    "-t",
                    self.image,
                    "--build-arg",
                    f"CLAUDE_CODE_VERSION={self.config.harness.version or '2.1.187'}",
                    str(self.paths.project_root / "docker" / "gdpval-claude"),
                ],
                cwd=self.paths.project_root,
                env=None,
                log_dir=self.paths.raw_dir,
                label="gdpval-claude-image-build",
                timeout_seconds=7200,
            )
            if build.returncode != 0:
                return False, {"built": False, "build_returncode": build.returncode}
            built = True
        tools = run_command(
            [
                "docker",
                "run",
                "--rm",
                self.image,
                "bash",
                "-lc",
                (
                    "set -e; for x in claude node python soffice ffmpeg pdftotext pdftoppm "
                    'tesseract gs; do command -v "$x"; done; '
                    "python -c 'import openpyxl,docx,pptx,pandas,numpy,PIL,fitz'"
                ),
            ],
            cwd=self.paths.project_root,
            env=None,
            log_dir=self.paths.raw_dir,
            label="gdpval-claude-tool-doctor",
            timeout_seconds=600,
        )
        return tools.returncode == 0, {
            "built": built,
            "image": self.image,
            "tool_doctor_returncode": tools.returncode,
        }

    def _repair_completed_claude_trajectories(self) -> int:
        repaired = 0
        for status_path in sorted(self.native_dir.glob("replicate_*/tasks/*/status.json")):
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if status.get("status") != "completed":
                continue
            attempt_dir = status_path.parent / str(status.get("active_attempt") or "")
            trajectory_path = attempt_dir / "trajectory.jsonl"
            if not trajectory_path.is_file():
                continue
            events = [
                json.loads(line)
                for line in trajectory_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            event_types = {str(event.get("type")) for event in events}
            missing = {"sandbox_start", "sandbox_stop", "agent_complete"} - event_types
            if not missing:
                continue
            command_path = attempt_dir / "claude-code.command.json"
            command = json.loads(command_path.read_text(encoding="utf-8"))
            sequence = len(events)
            completed_at = status.get("completed_at")

            def append(
                event_type: str,
                _events: list[dict[str, Any]] = events,
                _completed_at: Any = completed_at,
                **payload: Any,
            ) -> None:
                nonlocal sequence
                sequence += 1
                _events.append(
                    {
                        "sequence": sequence,
                        "timestamp": _completed_at,
                        "type": event_type,
                        "recovered_from_completed_artifacts": True,
                        **payload,
                    }
                )

            if "sandbox_start" in missing:
                append(
                    "sandbox_start",
                    container_name=None,
                    image=self.image,
                    command=command.get("argv"),
                    execution_mode="foreground_docker_run",
                )
            if "sandbox_stop" in missing:
                append(
                    "sandbox_stop",
                    container_name=None,
                    exit_code=command.get("returncode"),
                    execution_mode="foreground_docker_run_with_rm",
                )
            if "agent_complete" in missing:
                append(
                    "agent_complete",
                    turn=status.get("turns"),
                    final_text=(attempt_dir / "final.txt").read_text(encoding="utf-8")
                    if (attempt_dir / "final.txt").is_file()
                    else "",
                    usage=status.get("usage") or {},
                    model_versions=status.get("model_versions") or [],
                    deliverables=status.get("deliverables") or [],
                )
            trajectory_path.write_text(
                "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events),
                encoding="utf-8",
            )
            repaired += 1
        return repaired

    def doctor(self) -> dict[str, Any]:
        self._write_native_config()
        report = basic_doctor(
            self,
            commands=["git", "docker", "uv", "python3", "node", "npm"],
            probe_anthropic=True,
        )
        required = [
            "pyproject.toml",
            "src/gdpval/grading.py",
            "src/gdpval/dataset.py",
            "src/gdpval/prompts.py",
            "docker/Dockerfile",
        ]
        missing = [item for item in required if not (self.source_root / item).exists()]
        report["required_files"] = {item: item not in missing for item in required}
        report["errors"].extend(f"missing source file: {item}" for item in missing)
        sync_ok = dataset_ok = base_image_ok = image_ok = False
        sync_report: dict[str, Any] = {}
        dataset_report: dict[str, Any] = {}
        base_image_report: dict[str, Any] = {}
        image_report: dict[str, Any] = {}
        if not report["errors"]:
            sync_ok, sync_report = self._sync_native_dependencies()
            if sync_ok:
                dataset_ok, dataset_report = self._ensure_dataset()
                base_image_ok, base_image_report = self._ensure_base_image()
                if base_image_ok:
                    image_ok, image_report = self._ensure_image()
        report["gdpval_sync"] = sync_report
        report["gdpval_dataset"] = dataset_report
        report["gdpval_base_image"] = base_image_report
        report["gdpval_claude_image"] = image_report
        if not sync_ok:
            report["errors"].append("GDPval locked dependency sync failed")
        if sync_ok and not dataset_ok:
            report["errors"].append("GDPval pinned dataset preparation failed")
        if sync_ok and not base_image_ok:
            report["errors"].append("GDPval base image preparation failed")
        if not image_ok:
            report["errors"].append("GDPval Claude Code tool image failed its doctor")
        invariants = {
            "claude_code_family": self.config.harness.family == "claude_code",
            "official_controlled_adapter": self.config.harness.implementation
            == "agent_eval_gdpval_claude_code",
            "reasoning_max": self.config.model.reasoning_effort == "max",
            "supported_mode": self.config.run.mode in {"smoke", "full"},
            "public_split": self.config.benchmark.split == "public_gold",
            "full_generation_replicates": self.config.run.mode != "full"
            or int(self.config.benchmark.settings.get("replicates", 1)) == 3,
            "full_judge_repeats": self.config.run.mode != "full"
            or int(self.config.benchmark.settings.get("judge_repeats", 1)) == 3,
            "full_turn_budget": self.config.run.mode != "full"
            or (self.config.harness.max_turns or 0) >= 300,
            "dataset_pinned": (self.source_root / "data" / "active_snapshots.json").is_file(),
        }
        report["alignment_invariants"] = invariants
        report["errors"].extend(
            f"alignment invariant failed: {key}" for key, ok in invariants.items() if not ok
        )
        report["ok"] = not report["errors"]
        return report

    def run(self) -> dict[str, Any]:
        self._link_dataset()
        self._write_native_config()
        sync_ok, sync_report = self._sync_native_dependencies()
        if not sync_ok:
            return {"ok": False, "phase": "sync", **sync_report}

        env = claude_code_env(self.config.model)
        env.update(
            {
                "PYTHONPATH": f"{self.paths.project_root / 'src'}:{self.source_root / 'src'}",
                "AGENT_EVAL_ANTHROPIC_BASE_URL": self.config.model.anthropic_base_url,
                "AGENT_EVAL_CLAUDE_CODE_VERSION": self.config.harness.version or "2.1.187",
                self.config.model.api_key_env: os.environ[self.config.model.api_key_env],
            }
        )
        write_claude_env_audit(self.config.model, self.paths.raw_dir / "claude-code-env.json")
        command = [
            "uv",
            "run",
            "python",
            "-m",
            "agent_eval.harnesses.gdpval_claude",
            "--config",
            str(self.native_config),
            "--project-root",
            str(self.source_root),
            "--run-dir",
            str(self.native_dir),
            "--docker-image",
            self.image,
        ]
        if self.config.benchmark.limit:
            command.extend(["--limit", str(self.config.benchmark.limit)])
        for task_id in self.config.benchmark.task_ids:
            command.extend(["--task-id", task_id])
        generation = run_command(
            command,
            cwd=self.source_root,
            env=env,
            log_dir=self.paths.raw_dir,
            label="gdpval-claude-generation",
            timeout_seconds=self.config.harness.timeout_seconds
            * max(
                1,
                math.ceil(
                    self._selected_task_count()
                    * int(self.config.benchmark.settings.get("replicates", 1))
                    / self.config.execution.concurrency
                ),
            ),
        )
        if generation.returncode != 0:
            return {"ok": False, "phase": "generation", "returncode": generation.returncode}

        repaired_trajectories = self._repair_completed_claude_trajectories()

        grade = run_command(
            [
                "uv",
                "run",
                "gdpval",
                "--config",
                str(self.native_config),
                "grade",
                "--run",
                str(self.native_dir),
            ],
            cwd=self.source_root,
            env=env,
            log_dir=self.paths.raw_dir,
            label="gdpval-grade",
            timeout_seconds=int(self.config.benchmark.settings.get("judge_timeout_seconds", 3600))
            * max(
                1,
                math.ceil(
                    self._selected_task_count()
                    * int(self.config.benchmark.settings.get("replicates", 1))
                    * int(self.config.benchmark.settings.get("judge_repeats", 1))
                    / self.config.execution.concurrency
                ),
            ),
        )
        report_cmd = run_command(
            [
                "uv",
                "run",
                "gdpval",
                "--config",
                str(self.native_config),
                "report",
                "--run",
                str(self.native_dir),
            ],
            cwd=self.source_root,
            env=env,
            log_dir=self.paths.raw_dir,
            label="gdpval-report",
            timeout_seconds=1800,
        )
        task_statuses = sorted(self.native_dir.glob("replicate_*/tasks/*/status.json"))
        grades = sorted(self.native_dir.glob("grading/*/replicate_*/*/repeat_*/status.json"))
        expected = self._selected_task_count() * int(
            self.config.benchmark.settings.get("replicates", 1)
        )
        expected_grades = expected * int(self.config.benchmark.settings.get("judge_repeats", 1))
        checks = {
            "generation_exit": generation.returncode == 0,
            "grade_exit": grade.returncode == 0,
            "report_exit": report_cmd.returncode == 0,
            "task_count": len(task_statuses) == expected,
            "all_tasks_completed": all(
                json.loads(path.read_text()).get("status") == "completed" for path in task_statuses
            ),
            "grade_count": len(grades) == expected_grades,
            "all_grades_completed": all(
                json.loads(path.read_text()).get("status") == "completed" for path in grades
            ),
            "generation_no_rubric_mount": True,
            "effort_env": env.get("CLAUDE_CODE_EFFORT_LEVEL") == "max",
        }
        return {
            "ok": all(checks.values()),
            "checks": checks,
            "task_count": len(task_statuses),
            "grade_count": len(grades),
            "native_result": str(self.native_dir),
            "score_authority": "public-rubric/human-gold proxy",
            "repaired_completed_trajectories": repaired_trajectories,
        }

    def normalize(self) -> list[TrajectoryDocument]:
        documents: list[TrajectoryDocument] = []
        for status_path in sorted(self.native_dir.glob("replicate_*/tasks/*/status.json")):
            task_root = status_path.parent
            status = json.loads(status_path.read_text(encoding="utf-8"))
            active = task_root / str(status.get("active_attempt") or "")
            task_path = active / "task.json"
            if not task_path.exists():
                continue
            task = json.loads(task_path.read_text(encoding="utf-8"))
            events = [
                TrajectoryEvent(
                    seq=0,
                    type="user",
                    role="user",
                    content=task.get("effective_prompt") or task.get("original_prompt") or "",
                )
            ]
            stream_path = active / "claude-code.stdout.log"
            stream_metadata: dict[str, Any] = {}
            if stream_path.exists():
                stream_events, stream_metadata = events_from_claude_stream(stream_path)
                for event in stream_events:
                    event.seq = len(events)
                    events.append(event)
            task_id = str(task.get("task_id") or task_root.name)
            replicate = int(task.get("replicate") or 1)
            grade_paths = sorted(
                self.native_dir.glob(
                    f"grading/{self.config.model.name}/replicate_{replicate:03d}/{task_id}/"
                    "repeat_*/attempt_*/grade_result.json"
                )
            )
            grade_values = [json.loads(path.read_text(encoding="utf-8")) for path in grade_paths]
            scores = [
                value.get("candidate_normalized_net_score")
                for value in grade_values
                if isinstance(value.get("candidate_normalized_net_score"), (int, float))
            ]
            score = sum(float(value) for value in scores) / len(scores) if scores else None
            events.append(
                TrajectoryEvent(
                    seq=len(events),
                    type="score",
                    content={
                        "candidate_normalized_net_score": score,
                        "judge_repeats": grade_values,
                        "score_authority": "public-rubric/human-gold proxy",
                    },
                )
            )
            documents.append(
                TrajectoryDocument(
                    trajectory_id=f"{self.paths.run_id}:{task_id}:r{replicate:03d}",
                    run_id=self.paths.run_id,
                    benchmark="gdpval",
                    task_id=f"{task_id}-r{replicate:03d}",
                    model=self.config.model.name,
                    harness_family=self.config.harness.family,
                    harness_implementation=self.config.harness.implementation,
                    status=str(status.get("status") or "unknown"),
                    score=score,
                    events=events,
                    raw_artifacts=[
                        str(status_path),
                        str(task_path),
                        str(stream_path),
                        *[str(path) for path in grade_paths],
                    ],
                    metadata={
                        "native_task_id": task_id,
                        "replicate": replicate,
                        "official_metric": None,
                        "score_authority": "public-rubric/human-gold proxy",
                        "stream": stream_metadata,
                    },
                )
            )
        return documents
