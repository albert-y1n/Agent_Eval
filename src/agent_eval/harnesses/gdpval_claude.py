from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import threading
from pathlib import Path
from typing import Any

from gdpval.agent import collect_deliverable_manifest
from gdpval.config import Config, load_config
from gdpval.dataset import (
    load_active_snapshots,
    stage_files,
    task_records,
    validate_generation_dataset,
)
from gdpval.prompts import generation_prompt
from gdpval.run import (
    _initial_manifest,
    _next_attempt,
    _select_tasks,
    _summarize_results,
    _task_start_metadata,
    _write_task_status,
    latest_successful_attempt,
    run_lock,
)
from gdpval.sandbox import make_writable_directory
from gdpval.trajectory import TrajectoryWriter, atomic_write_json, utc_now

from agent_eval.claude_code import write_claude_config
from agent_eval.process import run_command


def _stream_summary(path: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "ok": False,
        "turns": 0,
        "final_text": "",
        "usage": {},
        "model_versions": [],
    }
    models: set[str] = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "assistant":
            summary["turns"] += 1
            message = event.get("message") or {}
            if isinstance(message.get("model"), str):
                models.add(message["model"])
        elif event.get("type") == "result":
            summary["ok"] = event.get("subtype") == "success" and not bool(event.get("is_error"))
            summary["final_text"] = str(event.get("result") or "")
            summary["usage"] = event.get("usage") or {}
    summary["model_versions"] = sorted(models)
    return summary


def _usage(summary: dict[str, Any]) -> dict[str, Any]:
    value = summary.get("usage") or {}
    return {
        "calls": int(summary.get("turns") or 0),
        "input_tokens": int(value.get("input_tokens") or 0),
        "cached_input_tokens": int(
            value.get("cache_read_input_tokens") or value.get("cache_read_tokens") or 0
        ),
        "output_tokens": int(value.get("output_tokens") or 0),
        "reasoning_tokens": int(
            (value.get("output_tokens_details") or {}).get("reasoning_tokens") or 0
        ),
        "raw": [value] if value else [],
    }


def run_one(
    *,
    task: Any,
    replicate: int,
    run_dir: Path,
    project_root: Path,
    docker_image: str,
    config: Config,
    force: bool,
) -> dict[str, Any]:
    snapshots = load_active_snapshots(project_root)
    task_root = run_dir / f"replicate_{replicate:03d}" / "tasks" / task.task_id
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
    prompt_path = attempt_dir / "prompt.txt"
    prompt_path.write_text(prompt, encoding="utf-8")
    start_meta = _task_start_metadata(
        task,
        replicate,
        attempt_number,
        config,
        snapshots["generation"],
    )
    start_meta["generation_harness"] = {
        "family": "claude_code",
        "version": os.environ.get("AGENT_EVAL_CLAUDE_CODE_VERSION", "2.1.187"),
        "reasoning_effort": "max",
        "explicit_cli_effort": True,
        "docker_image": docker_image,
    }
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
            snapshots["generation"],
            task.reference_files,
            reference_dir,
            prefix="reference_files",
            flatten_hash_directory=True,
        )
        atomic_write_json(attempt_dir / "reference_manifest.json", reference_manifest)
        trajectory.append("reference_files_staged", files=reference_manifest)

        config_dir = attempt_dir / "claude-config"
        write_claude_config(config_dir, allow_web_search=config.agent.enable_web_search)
        config_dir.chmod(0o777)
        api_key = os.environ[config.model.api_key_env]
        env = {
            "ANTHROPIC_BASE_URL": os.environ["AGENT_EVAL_ANTHROPIC_BASE_URL"],
            "ANTHROPIC_AUTH_TOKEN": api_key,
            "ANTHROPIC_API_KEY": api_key,
            "ANTHROPIC_MODEL": config.model.model,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": config.model.model,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": config.model.model,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": config.model.model,
            "CLAUDE_CODE_SUBAGENT_MODEL": config.model.model,
            "CLAUDE_CODE_EFFORT_LEVEL": "max",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "DISABLE_AUTOUPDATER": "1",
            "DISABLE_TELEMETRY": "1",
            "DISABLE_UPDATES": "1",
        }
        env[config.model.api_key_env] = os.environ[config.model.api_key_env]
        env["CLAUDE_CONFIG_DIR"] = "/home/appuser/.claude"
        env["IS_SANDBOX"] = "1"
        env["AGENT_EVAL_REASONING_EFFORT"] = "max"
        container_name = (
            f"agent-eval-gdpval-{replicate}-{task.task_id[:24]}-{attempt_number}"
        ).replace("_", "-")
        command = [
            "docker",
            "run",
            "--rm",
            "-i",
            "--name",
            container_name,
            "--cpus",
            str(config.sandbox.cpus),
            "--memory",
            config.sandbox.memory,
            "--pids-limit",
            str(config.sandbox.pids_limit),
            "--network",
            "bridge" if config.agent.enable_container_network else "none",
            "-v",
            f"{reference_dir.resolve()}:/workspace/reference_files:ro",
            "-v",
            f"{deliverable_dir.resolve()}:/workspace/deliverable_files:rw",
            "-v",
            f"{config_dir.resolve()}:/home/appuser/.claude:rw",
            "-w",
            "/workspace",
        ]
        for name in sorted(env):
            command.extend(["-e", name])
        command.extend(
            [
                docker_image,
                "claude",
                "--verbose",
                "--output-format",
                "stream-json",
                "--print",
                "--permission-mode",
                "bypassPermissions",
                "--settings",
                "/home/appuser/.claude/settings.json",
                "--model",
                config.model.model,
                "--effort",
                "max",
                "--max-turns",
                str(config.agent.max_turns),
            ]
        )
        trajectory.append(
            "claude_code_request",
            model=config.model.model,
            reasoning_effort="max",
            effort_source="explicit --effort max plus CLAUDE_CODE_EFFORT_LEVEL=max",
            max_turns=config.agent.max_turns,
            docker_image=docker_image,
            mounted_paths={
                "reference_files": "read_only",
                "deliverable_files": "read_write",
                "rubric": "not_mounted",
                "human_gold": "not_mounted",
            },
        )
        trajectory.append(
            "sandbox_start",
            container_name=container_name,
            image=docker_image,
            command=command,
            execution_mode="foreground_docker_run",
        )
        result = run_command(
            command,
            cwd=attempt_dir,
            env=env,
            log_dir=attempt_dir,
            label="claude-code",
            timeout_seconds=config.agent.task_timeout_seconds,
            stdin_path=prompt_path,
        )
        trajectory.append(
            "sandbox_stop",
            container_name=container_name,
            exit_code=result.returncode,
            execution_mode="foreground_docker_run_with_rm",
        )
        stream_path = Path(result.stdout_path)
        stream = _stream_summary(stream_path)
        trajectory.append(
            "claude_code_result",
            returncode=result.returncode,
            stream_summary=stream,
            stream_path=stream_path.name,
        )
        if result.returncode != 0 or not stream["ok"]:
            raise RuntimeError(
                f"Claude Code failed: returncode={result.returncode}, subtype_success={stream['ok']}"
            )
        final_text = str(stream.get("final_text") or "")
        (attempt_dir / "final.txt").write_text(final_text, encoding="utf-8")
        deliverables = collect_deliverable_manifest(deliverable_dir)
        atomic_write_json(attempt_dir / "deliverable_manifest.json", deliverables)
        trajectory.append(
            "agent_complete",
            turn=int(stream.get("turns") or 0),
            final_text=final_text,
            usage=_usage(stream),
            model_versions=stream.get("model_versions") or [],
            deliverables=deliverables,
        )
        status = {
            "status": "completed",
            "task_id": task.task_id,
            "replicate": replicate,
            "attempt": attempt_number,
            "completed_at": utc_now(),
            "turns": int(stream.get("turns") or 0),
            "usage": _usage(stream),
            "model_versions": stream.get("model_versions") or [],
            "deliverables": deliverables,
            "has_final_text": bool(final_text),
            "generation_harness": "claude_code",
            "reasoning_effort": "max",
        }
        _write_task_status(task_root, attempt_dir, status)
        return {**status, "attempt_dir": str(attempt_dir)}
    except Exception as exc:  # noqa: BLE001 - isolate one failed benchmark task.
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--docker-image", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--task-id", action="append", default=[])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    project_root = Path(args.project_root).resolve()
    run_dir = Path(args.run_dir).resolve()
    snapshots = load_active_snapshots(project_root)
    records = task_records(snapshots["generation"], config.dataset.split)
    validate_generation_dataset(records)
    selected = _select_tasks(records, set(args.task_id) or None, args.limit, None)
    if not selected:
        raise SystemExit("task selection is empty")

    with run_lock(run_dir):
        manifest = _initial_manifest(
            run_id=run_dir.name,
            config=config,
            project_root=project_root,
            snapshots=snapshots,
            selected=selected,
        )
        manifest["generation_harness"] = {
            "family": "claude_code",
            "implementation": "agent_eval_gdpval_claude_code",
            "version": os.environ.get("AGENT_EVAL_CLAUDE_CODE_VERSION", "2.1.187"),
            "reasoning_effort": "max",
            "explicit_cli_effort": True,
        }
        manifest_path = run_dir / "run_manifest.json"
        atomic_write_json(manifest_path, manifest)
        jobs = [
            (replicate, task)
            for replicate in range(1, config.agent.replicates + 1)
            for task in selected
        ]
        results: list[dict[str, Any]] = []
        lock = threading.Lock()

        def execute(job: tuple[int, Any]) -> dict[str, Any]:
            replicate, task = job
            value = run_one(
                task=task,
                replicate=replicate,
                run_dir=run_dir,
                project_root=project_root,
                docker_image=args.docker_image,
                config=config,
                force=args.force,
            )
            with lock:
                results.append(value)
                atomic_write_json(
                    manifest_path,
                    {
                        **manifest,
                        "updated_at": utc_now(),
                        "status": "running",
                        "progress": _summarize_results(results),
                    },
                )
            print(
                f"[{len(results)}/{len(jobs)}] r{replicate:03d} {task.task_id} {value['status']}",
                flush=True,
            )
            return value

        with concurrent.futures.ThreadPoolExecutor(max_workers=config.agent.concurrency) as pool:
            list(pool.map(execute, jobs))
        summary = _summarize_results(results)
        atomic_write_json(
            manifest_path,
            {
                **manifest,
                "updated_at": utc_now(),
                "completed_at": utc_now(),
                "status": "completed"
                if summary["counts"].get("failed", 0) == 0
                else "completed_with_errors",
                "progress": summary,
            },
        )


if __name__ == "__main__":
    main()
