from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import platform
import re
import socket
import sys
import threading
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .agent import run_generation_agent
from .config import Config, require_api_key
from .dataset import (
    Snapshot,
    TaskRecord,
    load_active_snapshots,
    reference_snapshot_compatibility,
    snapshot_dict,
    stage_files,
    task_records,
    validate_generation_dataset,
)
from .deepseek import DeepSeekResponsesClient
from .prompts import generation_prompt
from .sandbox import DockerSandbox, image_digest, image_exists, make_writable_directory
from .trajectory import TrajectoryWriter, atomic_write_json, utc_now


RUN_MANIFEST_VERSION = 1


def make_run_id(config: Config) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    profile = config.agent.profile.replace("_", "-")
    return f"{timestamp}_{config.model.model}_{profile}"


def source_tree_hash(project_root: Path) -> str:
    digest = hashlib.sha256()
    roots = [
        project_root / "src",
        project_root / "config",
        project_root / "docker",
        project_root / "scripts",
    ]
    files = [project_root / "pyproject.toml"]
    for root in roots:
        if root.exists():
            files.extend(
                path
                for path in root.rglob("*")
                if path.is_file()
                and "__pycache__" not in path.parts
                and path.suffix not in {".pyc", ".pyo"}
            )
    for path in sorted(set(files)):
        relative = path.relative_to(project_root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        data = path.read_bytes()
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def _config_hash(config: Config) -> str:
    return hashlib.sha256(config.canonical_json().encode("utf-8")).hexdigest()


def _sanitize_task_id(task_id: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]", "-", task_id)
    if value != task_id:
        raise ValueError(f"task_id contains unsafe path characters: {task_id!r}")
    return value


@contextmanager
def run_lock(run_dir: Path) -> Iterable[None]:
    lock_path = run_dir / ".run.lock"
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        try:
            owner = lock_path.read_text(encoding="utf-8").strip()
        except OSError:
            owner = "unknown"
        raise RuntimeError(f"run is already locked ({owner}); remove {lock_path} if stale") from exc
    try:
        os.write(descriptor, f"pid={os.getpid()} host={socket.gethostname()} at={utc_now()}\n".encode())
        os.close(descriptor)
        yield
    finally:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def _next_attempt(task_root: Path) -> tuple[int, Path]:
    numbers: list[int] = []
    for path in task_root.glob("attempt_*"):
        try:
            numbers.append(int(path.name.split("_", 1)[1]))
        except (IndexError, ValueError):
            continue
    number = max(numbers, default=0) + 1
    return number, task_root / f"attempt_{number:03d}"


def _status(task_root: Path) -> dict[str, Any] | None:
    path = task_root / "status.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def latest_successful_attempt(task_root: Path) -> Path | None:
    status = _status(task_root)
    if not status or status.get("status") != "completed":
        return None
    value = status.get("active_attempt")
    if not isinstance(value, str):
        return None
    path = task_root / value
    return path if path.is_dir() else None


def _write_task_status(task_root: Path, attempt_dir: Path, value: dict[str, Any]) -> None:
    atomic_write_json(attempt_dir / "status.json", value)
    root_value = {**value, "active_attempt": attempt_dir.name}
    atomic_write_json(task_root / "status.json", root_value)


def _task_start_metadata(
    task: TaskRecord,
    replicate: int,
    attempt: int,
    config: Config,
    snapshot: Snapshot,
) -> dict[str, Any]:
    return {
        "task_id": task.task_id,
        "sector": task.sector,
        "occupation": task.occupation,
        "replicate": replicate,
        "attempt": attempt,
        "dataset": snapshot_dict(snapshot),
        "model": {
            "provider": config.model.provider,
            "model": config.model.model,
            "base_url": config.model.base_url,
            "reasoning_effort": config.model.reasoning_effort,
            "temperature": config.model.temperature,
            "top_p": config.model.top_p,
        },
        "agent": asdict(config.agent),
        "sandbox": asdict(config.sandbox),
    }


def run_one_task(
    *,
    task: TaskRecord,
    replicate: int,
    run_dir: Path,
    generation_snapshot: Snapshot,
    config: Config,
    api_key: str,
    force: bool,
) -> dict[str, Any]:
    safe_id = _sanitize_task_id(task.task_id)
    task_root = run_dir / f"replicate_{replicate:03d}" / "tasks" / safe_id
    existing = latest_successful_attempt(task_root)
    if existing is not None and not force:
        return {
            "task_id": task.task_id,
            "replicate": replicate,
            "status": "skipped_completed",
            "attempt_dir": str(existing),
        }

    attempt_number, attempt_dir = _next_attempt(task_root)
    attempt_dir.mkdir(parents=True, exist_ok=False)
    trajectory = TrajectoryWriter(attempt_dir)
    reference_dir = attempt_dir / "reference_files"
    deliverable_dir = attempt_dir / "deliverable_files"
    make_writable_directory(deliverable_dir)
    prompt = generation_prompt(task.prompt, config.agent.profile)
    start_meta = _task_start_metadata(task, replicate, attempt_number, config, generation_snapshot)
    trajectory.append("task_start", **start_meta, prompt=prompt)
    atomic_write_json(
        attempt_dir / "task.json",
        {
            **start_meta,
            "original_prompt": task.prompt,
            "effective_prompt": prompt,
            "reference_files": list(task.reference_files),
        },
    )
    _write_task_status(
        task_root,
        attempt_dir,
        {
            "status": "running",
            "task_id": task.task_id,
            "replicate": replicate,
            "attempt": attempt_number,
            "started_at": utc_now(),
        },
    )

    try:
        reference_manifest = stage_files(
            generation_snapshot,
            task.reference_files,
            reference_dir,
            prefix="reference_files",
            flatten_hash_directory=True,
        )
        atomic_write_json(attempt_dir / "reference_manifest.json", reference_manifest)
        trajectory.append("reference_files_staged", files=reference_manifest)
        mounts = {
            reference_dir: ("/workspace/reference_files", True),
            deliverable_dir: ("/workspace/deliverable_files", False),
        }
        with DeepSeekResponsesClient(config.model, api_key) as client:
            with DockerSandbox(
                config,
                mounts,
                trajectory,
                purpose=f"gen-r{replicate:03d}",
            ) as sandbox:
                result = run_generation_agent(
                    prompt=prompt,
                    user_id=f"gdpval-{task.task_id}-r{replicate:03d}",
                    client=client,
                    sandbox=sandbox,
                    trajectory=trajectory,
                    config=config,
                    deliverable_dir=deliverable_dir,
                )
        status = {
            "status": "completed",
            "task_id": task.task_id,
            "replicate": replicate,
            "attempt": attempt_number,
            "completed_at": result.completed_at,
            "turns": result.turns,
            "usage": result.usage,
            "model_versions": list(result.model_versions),
            "deliverables": list(result.deliverables),
            "has_final_text": bool(result.final_text),
        }
        _write_task_status(task_root, attempt_dir, status)
        return {**status, "attempt_dir": str(attempt_dir)}
    except BaseException as exc:
        trajectory.append("task_error", error_type=type(exc).__name__, error=str(exc))
        status = {
            "status": "failed",
            "task_id": task.task_id,
            "replicate": replicate,
            "attempt": attempt_number,
            "failed_at": utc_now(),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        _write_task_status(task_root, attempt_dir, status)
        return {**status, "attempt_dir": str(attempt_dir)}


def _initial_manifest(
    *,
    run_id: str,
    config: Config,
    project_root: Path,
    snapshots: dict[str, Snapshot],
    selected: list[TaskRecord],
) -> dict[str, Any]:
    return {
        "manifest_version": RUN_MANIFEST_VERSION,
        "run_id": run_id,
        "created_at": utc_now(),
        "status": "running",
        "config": config.as_dict(),
        "config_sha256": _config_hash(config),
        "source_tree_sha256": source_tree_hash(project_root),
        "dataset": {name: snapshot_dict(value) for name, value in snapshots.items()},
        "dataset_reference_compatibility": reference_snapshot_compatibility(
            snapshots["generation"], snapshots["grading"], config.dataset.split
        ),
        "selection": {
            "task_count": len(selected),
            "task_ids": [task.task_id for task in selected],
            "replicates": config.agent.replicates,
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "hostname": socket.gethostname(),
            "docker_image": config.sandbox.image,
            "docker_image_digest": image_digest(config.sandbox.image),
        },
        "model_alias_note": (
            "deepseek-v4-flash is a provider alias; exact response.model values are retained "
            "in every trajectory and task status"
        ),
        "official_protocol_alignment": {
            "aligned": [
                "220-task public gold subset",
                "three independent samples per prompt",
                "web search plus file/code execution tools for generation",
                "three independent pairwise judgments per sample",
                "blinded candidate-versus-human-gold comparison",
            ],
            "intentional_or_unavoidable_deviations": [
                "DeepSeek V4 Flash was not one of the models in the GDPval paper",
                "reasoning_effort=max is the requested DeepSeek-specific setting, not a paper headline setting",
                "the original OpenAI harness used code interpreter and background sampling",
                "the local automated judge is DeepSeek rather than the paper's automated grader",
                "original headline scores require occupation-matched human pairwise grading",
                "exact v2 public-rubric point summation is the requested local proxy rule, not a "
                "published headline-human decision rule",
                "the public human-gold snapshot has files but no human final-text field; candidate "
                "final text is retained because the benchmark grades it, which can weaken blinding",
                "the v2 public-rubric release changes reference content for some v1 tasks; "
                "generation and judging both use the v1 references that the candidate saw",
            ],
        },
    }


def _select_tasks(
    records: list[TaskRecord],
    task_ids: set[str] | None,
    limit: int | None,
    occupation: str | None,
) -> list[TaskRecord]:
    selected = records
    if task_ids is not None:
        known = {record.task_id for record in records}
        missing = sorted(task_ids - known)
        if missing:
            raise ValueError(f"unknown task ids: {', '.join(missing)}")
        selected = [record for record in selected if record.task_id in task_ids]
    if occupation is not None:
        selected = [record for record in selected if record.occupation == occupation]
        if not selected:
            raise ValueError(f"no tasks matched occupation {occupation!r}")
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        selected = selected[:limit]
    return selected


def _summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    usage = {
        "calls": 0,
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
    }
    for result in results:
        status = str(result.get("status", "unknown"))
        counts[status] = counts.get(status, 0) + 1
        task_usage = result.get("usage") or {}
        if isinstance(task_usage, dict):
            for key in usage:
                value = task_usage.get(key, 0)
                if isinstance(value, (int, float)):
                    usage[key] += int(value)
    return {"counts": counts, "usage": usage, "total": len(results)}


def run_batch(
    *,
    config: Config,
    project_root: Path,
    run_id: str | None = None,
    task_ids: set[str] | None = None,
    limit: int | None = None,
    occupation: str | None = None,
    force: bool = False,
) -> Path:
    if not image_exists(config.sandbox.image):
        raise RuntimeError(
            f"Docker image {config.sandbox.image!r} is missing; run `gdpval build-image`"
        )
    api_key = require_api_key(config)
    snapshots = load_active_snapshots(project_root)
    records = task_records(snapshots["generation"], config.dataset.split)
    validate_generation_dataset(records)
    selected = _select_tasks(records, task_ids, limit, occupation)
    if not selected:
        raise ValueError("task selection is empty")
    run_id = run_id or make_run_id(config)
    output_root = Path(config.output.root)
    if not output_root.is_absolute():
        output_root = project_root / output_root
    run_dir = output_root / run_id

    with run_lock(run_dir):
        manifest_path = run_dir / "run_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("config_sha256") != _config_hash(config):
                raise RuntimeError("existing run has a different config; choose a new --run-id")
            current_source_hash = source_tree_hash(project_root)
            if manifest.get("source_tree_sha256") != current_source_hash:
                raise RuntimeError(
                    "existing run was created by a different source tree; choose a new --run-id"
                )
            recorded_dataset = manifest.get("dataset") or {}
            for role, snapshot in snapshots.items():
                recorded_revision = (recorded_dataset.get(role) or {}).get(
                    "resolved_revision"
                )
                if recorded_revision != snapshot.resolved_revision:
                    raise RuntimeError(
                        f"existing run uses a different {role} dataset revision; "
                        "choose a new --run-id"
                    )
            recorded_image = (manifest.get("environment") or {}).get(
                "docker_image_digest"
            )
            current_image = image_digest(config.sandbox.image)
            if recorded_image != current_image:
                raise RuntimeError(
                    "existing run uses a different Docker image digest; choose a new --run-id"
                )
            old_ids = manifest.get("selection", {}).get("task_ids")
            if old_ids != [task.task_id for task in selected]:
                raise RuntimeError("existing run has a different task selection")
        else:
            manifest = _initial_manifest(
                run_id=run_id,
                config=config,
                project_root=project_root,
                snapshots=snapshots,
                selected=selected,
            )
            atomic_write_json(manifest_path, manifest)

        jobs = [
            (replicate, task)
            for replicate in range(1, config.agent.replicates + 1)
            for task in selected
        ]
        results: list[dict[str, Any]] = []
        result_lock = threading.Lock()

        def execute(job: tuple[int, TaskRecord]) -> dict[str, Any]:
            replicate, task = job
            result = run_one_task(
                task=task,
                replicate=replicate,
                run_dir=run_dir,
                generation_snapshot=snapshots["generation"],
                config=config,
                api_key=api_key,
                force=force,
            )
            with result_lock:
                results.append(result)
                current = {
                    **manifest,
                    "updated_at": utc_now(),
                    "status": "running",
                    "progress": _summarize_results(results),
                }
                atomic_write_json(manifest_path, current)
            print(
                f"[{len(results)}/{len(jobs)}] r{replicate:03d} {task.task_id} "
                f"{result['status']}",
                flush=True,
            )
            return result

        if config.agent.concurrency == 1:
            for job in jobs:
                execute(job)
        else:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=config.agent.concurrency
            ) as executor:
                list(executor.map(execute, jobs))

        summary = _summarize_results(results)
        final_manifest = {
            **manifest,
            "updated_at": utc_now(),
            "completed_at": utc_now(),
            "status": "completed" if summary["counts"].get("failed", 0) == 0 else "completed_with_errors",
            "progress": summary,
        }
        atomic_write_json(manifest_path, final_manifest)
    return run_dir


def iter_latest_task_attempts(run_dir: Path, replicate: int) -> Iterable[tuple[str, Path]]:
    tasks_dir = run_dir / f"replicate_{replicate:03d}" / "tasks"
    if not tasks_dir.is_dir():
        return
    for task_root in sorted(path for path in tasks_dir.iterdir() if path.is_dir()):
        attempt = latest_successful_attempt(task_root)
        if attempt is not None:
            yield task_root.name, attempt
