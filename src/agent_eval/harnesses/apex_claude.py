from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

import httpx
from huggingface_hub import hf_hub_download, snapshot_download

from agent_eval.claude_code import MCP_ONLY_DENIED_TOOLS, write_claude_config
from agent_eval.process import run_command

HF_DATASET = "mercor/apex-agents"
SUBSYSTEMS = ["filesystem", ".apps_data"]


def _resolved_revision(path: Path) -> str | None:
    parts = path.parts
    if "snapshots" not in parts:
        return None
    index = parts.index("snapshots")
    return parts[index + 1] if index + 1 < len(parts) else None


def _download_file(name: str, *, revision: str, cache_dir: Path) -> Path:
    return Path(
        hf_hub_download(
            HF_DATASET,
            name,
            repo_type="dataset",
            revision=revision,
            cache_dir=cache_dir,
            token=os.environ.get("HF_TOKEN") or None,
        )
    )


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.unlink(missing_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _file_record(path: Path, *, source: str | None = None) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "sha256": digest.hexdigest(),
        "bytes": path.stat().st_size,
        "source": source,
        "retained_path": str(path),
    }


def _wait_health(url: str, timeout: int = 180) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            response = httpx.get(f"{url}/health", timeout=5)
            if response.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise TimeoutError(f"APEX environment did not become healthy: {url}")


def _configure_apps(url: str, apps: dict[str, Any], timeout: int = 180) -> None:
    """Wait through transient app-service startup failures after /health is ready."""
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            response = httpx.post(f"{url}/apps", json=apps, timeout=600)
            if response.status_code not in {429, 502, 503, 504}:
                response.raise_for_status()
                return
            last_error = httpx.HTTPStatusError(
                f"transient APEX app-service response: {response.status_code}",
                request=response.request,
                response=response,
            )
        except (httpx.ConnectError, httpx.ReadError) as exc:
            last_error = exc
        time.sleep(2)
    raise TimeoutError(f"APEX app service did not become ready: {url}") from last_error


def _start_environment(image: str, name: str, *, cpus: str, memory: str) -> str:
    result = subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            name,
            "--cpus",
            cpus,
            "--memory",
            memory,
            "--pids-limit",
            "2048",
            "-p",
            "127.0.0.1::8080",
            image,
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "failed to start APEX environment")
    for _ in range(30):
        port = subprocess.run(
            ["docker", "port", name, "8080/tcp"],
            text=True,
            capture_output=True,
            check=False,
        )
        if port.returncode == 0 and port.stdout.strip():
            value = port.stdout.strip().splitlines()[0].rsplit(":", 1)[-1]
            url = f"http://127.0.0.1:{int(value)}"
            _wait_health(url)
            return url
        time.sleep(0.25)
    raise RuntimeError("Docker did not publish the APEX environment port")


def _populate_subsystems(root: Path, output_dir: Path, label: str, env_url: str) -> None:
    for subsystem in SUBSYSTEMS:
        subsystem_dir = root / subsystem
        if not subsystem_dir.exists():
            continue
        entries = list(subsystem_dir.rglob("*"))
        if not entries:
            continue
        archive = output_dir / f"{label}_{subsystem.replace('.', '')}.tar.gz"
        with tarfile.open(archive, "w:gz", dereference=True) as tar:
            for entry in entries:
                tar.add(
                    entry,
                    arcname=str(entry.relative_to(subsystem_dir)),
                    recursive=False,
                )
        with archive.open("rb") as handle:
            response = httpx.post(
                f"{env_url}/data/populate",
                files={"archive": (archive.name, handle, "application/gzip")},
                params={"subsystem": subsystem},
                timeout=600,
            )
        response.raise_for_status()
        archive.unlink(missing_ok=True)


def _tar_to_zip(source: Path, destination: Path) -> None:
    with (
        tarfile.open(source, "r:gz") as tar,
        zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as output,
    ):
        for member in tar.getmembers():
            if not member.isfile():
                continue
            handle = tar.extractfile(member)
            if handle is not None:
                output.writestr(member.name, handle.read())


def _claude_to_apex_trajectory(
    stream_path: Path,
    *,
    system_prompt: str,
    user_prompt: str,
    elapsed: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    pending_tools: dict[str, str] = {}
    result: dict[str, Any] = {}
    for line in stream_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "assistant":
            message = event.get("message") or {}
            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for block in message.get("content") or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text":
                    text_parts.append(str(block.get("text") or ""))
                elif block.get("type") in {"thinking", "reasoning"}:
                    reasoning_parts.append(str(block.get("thinking") or block.get("text") or ""))
                elif block.get("type") == "tool_use":
                    call_id = str(block.get("id") or f"call-{len(pending_tools)}")
                    tool_name = str(block.get("name") or "")
                    pending_tools[call_id] = tool_name
                    tool_calls.append(
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": json.dumps(
                                    block.get("input") or {}, ensure_ascii=False
                                ),
                            },
                        }
                    )
            value: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(text_parts),
            }
            if reasoning_parts:
                value["reasoning_content"] = "\n".join(reasoning_parts)
            if tool_calls:
                value["tool_calls"] = tool_calls
            messages.append(value)
        elif event.get("type") == "user":
            message = event.get("message") or {}
            for block in message.get("content") or []:
                if not isinstance(block, dict) or block.get("type") != "tool_result":
                    continue
                call_id = str(block.get("tool_use_id") or "")
                content = block.get("content") or ""
                if isinstance(content, list):
                    content = "\n".join(
                        str(item.get("text") or "")
                        for item in content
                        if isinstance(item, dict) and item.get("type") == "text"
                    )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": pending_tools.get(call_id),
                        "content": str(content),
                    }
                )
        elif event.get("type") == "result":
            result = event
    final_text = str(result.get("result") or "")
    if final_text and (
        not messages
        or messages[-1].get("role") != "assistant"
        or messages[-1].get("content") != final_text
    ):
        messages.append({"role": "assistant", "content": final_text})
    success = result.get("subtype") == "success" and not bool(result.get("is_error"))
    trajectory = {
        "messages": messages,
        "output": {"final_answer": final_text},
        "status": "completed" if success else "failed",
        "time_elapsed": elapsed,
        "evaluation_target": "target_agent",
    }
    return trajectory, result


def _run_task(
    task: dict[str, Any],
    world: dict[str, Any],
    *,
    source_root: Path,
    run_dir: Path,
    cache_dir: Path,
    dataset_revision: str,
    environment_image: str,
    claude_binary: Path,
    model: str,
    anthropic_base_url: str,
    grading_model: str,
    grading_api_base: str,
    timeout_seconds: int,
    max_turns: int,
    cpus: str,
    memory: str,
    retain_snapshots: bool,
) -> dict[str, Any]:
    task_id = str(task["task_id"])
    task_dir = run_dir / "tasks" / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    status_path = task_dir / "status.json"
    if status_path.exists():
        old = json.loads(status_path.read_text(encoding="utf-8"))
        if old.get("status") == "completed":
            return old
    for stale in [*task_dir.glob("world_*.zip"), task_dir / "final_snapshot.zip"]:
        stale.unlink(missing_ok=True)

    name = f"agent-eval-apex-{task_id[-12:]}-{uuid.uuid4().hex[:8]}"
    env_url = ""
    started = time.monotonic()
    try:
        env_url = _start_environment(environment_image, name, cpus=cpus, memory=memory)
        world_id = str(task["world_id"])
        world_source = _download_file(
            f"world_files_zipped/{world_id}.zip",
            revision=dataset_revision,
            cache_dir=cache_dir,
        )
        world_zip = task_dir / f"{world_id}.zip"
        _link_or_copy(world_source, world_zip)
        with tempfile.TemporaryDirectory() as temporary:
            with zipfile.ZipFile(world_zip) as archive:
                archive.extractall(temporary)
            _populate_subsystems(Path(temporary), task_dir, "world", env_url)

        if task.get("task_input_files"):
            prefix = f"task_files/{task_id}"
            snapshot = snapshot_download(
                HF_DATASET,
                repo_type="dataset",
                revision=dataset_revision,
                allow_patterns=[f"{prefix}/**"],
                cache_dir=cache_dir,
                token=os.environ.get("HF_TOKEN") or None,
            )
            overlay = Path(snapshot) / prefix
            if overlay.exists():
                _populate_subsystems(overlay, task_dir, "task", env_url)

        mcp_servers = json.loads(
            (
                source_root / "examples" / "hugging_face_task" / "mcp_config_all_oss_servers.json"
            ).read_text(encoding="utf-8")
        )
        _configure_apps(env_url, mcp_servers)

        system_prompt = (
            "You are completing an APEX-Agents task in an isolated professional workspace. "
            "Use the configured MCP tools to inspect and modify the remote workspace. "
            "Do not ask the user questions. Complete the task and give a concise final answer."
        )
        prompt_path = task_dir / "prompt.txt"
        prompt_path.write_text(f"{system_prompt}\n\nTASK\n{task['prompt']}\n", encoding="utf-8")
        initial_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task["prompt"]},
        ]
        (task_dir / "initial_messages.json").write_text(
            json.dumps(initial_messages, indent=2) + "\n", encoding="utf-8"
        )

        mcp_config = {
            "mcpServers": {
                "apex": {
                    "type": "http",
                    "url": f"{env_url}/mcp/",
                }
            }
        }
        mcp_path = task_dir / "claude-mcp.json"
        mcp_path.write_text(json.dumps(mcp_config, indent=2) + "\n", encoding="utf-8")
        config_dir = task_dir / "claude-config"
        settings_path = write_claude_config(config_dir, deny_local_tools=True)
        workspace = task_dir / "claude-workspace"
        workspace.mkdir(exist_ok=True)
        env = {
            "ANTHROPIC_BASE_URL": anthropic_base_url,
            "ANTHROPIC_API_KEY": os.environ["DEEPSEEK_API_KEY"],
            "ANTHROPIC_AUTH_TOKEN": os.environ["DEEPSEEK_API_KEY"],
            "ANTHROPIC_MODEL": model,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
            "CLAUDE_CODE_SUBAGENT_MODEL": model,
            "CLAUDE_CODE_EFFORT_LEVEL": "max",
            "CLAUDE_CONFIG_DIR": str(config_dir),
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "IS_SANDBOX": "1",
            "DISABLE_AUTOUPDATER": "1",
            "DISABLE_TELEMETRY": "1",
            "DISABLE_UPDATES": "1",
        }
        generation = run_command(
            [
                str(claude_binary),
                "--verbose",
                "--output-format",
                "stream-json",
                "--print",
                "--permission-mode",
                "bypassPermissions",
                "--settings",
                str(settings_path),
                "--strict-mcp-config",
                "--mcp-config",
                str(mcp_path),
                "--model",
                model,
                "--effort",
                "max",
                "--max-turns",
                str(max_turns),
            ],
            cwd=workspace,
            env=env,
            log_dir=task_dir,
            label="claude-code",
            timeout_seconds=timeout_seconds,
            stdin_path=prompt_path,
        )
        trajectory, claude_result = _claude_to_apex_trajectory(
            Path(generation.stdout_path),
            system_prompt=system_prompt,
            user_prompt=str(task["prompt"]),
            elapsed=time.monotonic() - started,
        )
        trajectory_id = f"agent_eval_{task_id}_{uuid.uuid4().hex[:8]}"
        trajectory_path = task_dir / "trajectory.json"
        trajectory_path.write_text(
            json.dumps(trajectory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        final_tar = task_dir / "final_snapshot.tar.gz"
        with httpx.stream("POST", f"{env_url}/data/snapshot", timeout=600) as snapshot_response:
            snapshot_response.raise_for_status()
            with final_tar.open("wb") as handle:
                for chunk in snapshot_response.iter_bytes(65536):
                    handle.write(chunk)
        final_zip = task_dir / "final_snapshot.zip"
        _tar_to_zip(final_tar, final_zip)
        final_tar.unlink(missing_ok=True)

        verifiers = [
            {
                "verifier_id": criterion["verifier_id"],
                "verifier_version": 1,
                "world_id": world_id,
                "task_id": task_id,
                "eval_config_id": "ec_output_llm",
                "verifier_values": {
                    "criteria": criterion["criteria"],
                    "is_primary_objective": index == 0,
                },
                "verifier_index": index,
                "verifier_dependencies": None,
            }
            for index, criterion in enumerate(task.get("rubric") or [])
        ]
        verifiers_path = task_dir / "verifiers.json"
        verifiers_path.write_text(json.dumps(verifiers, indent=2) + "\n", encoding="utf-8")
        grading_settings = {
            "llm_judge_model": grading_model,
            "llm_judge_extra_args": {
                "api_base": grading_api_base,
                "reasoning_effort": "max",
                "timeout": timeout_seconds,
            },
        }
        grading_settings_path = task_dir / "grading_settings.json"
        grading_settings_path.write_text(
            json.dumps(grading_settings, indent=2) + "\n", encoding="utf-8"
        )
        grades_path = task_dir / "grades.json"
        grading_env = {
            "DEEPSEEK_API_KEY": os.environ["DEEPSEEK_API_KEY"],
            "LITELLM_LOG": "ERROR",
        }
        grading = run_command(
            [
                "uv",
                "run",
                "python",
                "-m",
                "runner.main",
                "--grading-run-id",
                f"gr_{uuid.uuid4().hex[:12]}",
                "--trajectory-id",
                trajectory_id,
                "--initial-snapshot",
                str(world_zip),
                "--final-snapshot",
                str(final_zip),
                "--trajectory",
                str(trajectory_path),
                "--grading-settings",
                str(grading_settings_path),
                "--verifiers",
                str(verifiers_path),
                "--eval-configs",
                str(source_root / "examples" / "hugging_face_task" / "eval_configs.json"),
                "--scoring-config",
                str(source_root / "examples" / "hugging_face_task" / "scoring_config.json"),
                "--output",
                str(grades_path),
            ],
            cwd=source_root / "grading",
            env=grading_env,
            log_dir=task_dir,
            label="grading",
            timeout_seconds=timeout_seconds,
        )
        grades = json.loads(grades_path.read_text(encoding="utf-8")) if grades_path.exists() else {}
        score = (grades.get("scoring_results") or {}).get("final_score")
        snapshot_manifest_path = task_dir / "snapshot_manifest.json"
        snapshot_manifest = {
            "schema": "agent-eval.apex-snapshots.v1",
            "dataset_revision": dataset_revision,
            "retained_after_grading": retain_snapshots,
            "initial": _file_record(
                world_zip,
                source=f"{HF_DATASET}/world_files_zipped/{world_id}.zip",
            ),
            "final": _file_record(final_zip, source="official /data/snapshot endpoint"),
        }
        if not retain_snapshots:
            snapshot_manifest["initial"]["retained_path"] = None
            snapshot_manifest["final"]["retained_path"] = None
        snapshot_manifest_path.write_text(
            json.dumps(snapshot_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if not retain_snapshots:
            world_zip.unlink(missing_ok=True)
            final_zip.unlink(missing_ok=True)
        success = (
            generation.returncode == 0
            and trajectory["status"] == "completed"
            and grading.returncode == 0
            and score is not None
        )
        status = {
            "status": "completed" if success else "failed",
            "task_id": task_id,
            "world_id": world_id,
            "domain": task.get("domain"),
            "score": score,
            "generation_returncode": generation.returncode,
            "grading_returncode": grading.returncode,
            "reasoning_effort": "max",
            "mcp_only": True,
            "local_tools_denied": MCP_ONLY_DENIED_TOOLS,
            "snapshots_retained": retain_snapshots,
            "claude_result_subtype": claude_result.get("subtype"),
            "artifacts": {
                "trajectory": str(trajectory_path),
                "grades": str(grades_path),
                "verifiers": str(verifiers_path),
                "snapshot_manifest": str(snapshot_manifest_path),
            },
        }
        if retain_snapshots:
            status["artifacts"]["initial_snapshot"] = str(world_zip)
            status["artifacts"]["final_snapshot"] = str(final_zip)
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        return status
    except Exception as exc:  # noqa: BLE001 - isolate one failed benchmark task.
        status = {
            "status": "failed",
            "task_id": task_id,
            "world_id": task.get("world_id"),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        return status
    finally:
        if env_url:
            subprocess.run(
                ["docker", "rm", "-f", name],
                text=True,
                capture_output=True,
                check=False,
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--dataset-revision", default="main")
    parser.add_argument("--environment-image", required=True)
    parser.add_argument("--claude-binary", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--anthropic-base-url", required=True)
    parser.add_argument("--grading-model", required=True)
    parser.add_argument("--grading-api-base", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--task-id", action="append", default=[])
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--retries", type=int, default=0)
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--task-cpus", default="2")
    parser.add_argument("--task-memory", default="8g")
    parser.add_argument("--discard-snapshots-after-grading", action="store_true")
    args = parser.parse_args()

    source_root = Path(args.source_root).resolve()
    run_dir = Path(args.run_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tasks_path = _download_file(
        "tasks_and_rubrics.json", revision=args.dataset_revision, cache_dir=cache_dir
    )
    worlds_path = _download_file(
        "world_descriptions.json", revision=args.dataset_revision, cache_dir=cache_dir
    )
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
    worlds = {
        str(world["world_id"]): world
        for world in json.loads(worlds_path.read_text(encoding="utf-8"))
    }
    by_id = {str(task["task_id"]): task for task in tasks}
    if args.task_id:
        missing = sorted(set(args.task_id) - set(by_id))
        if missing:
            raise SystemExit(f"unknown APEX task IDs: {missing}")
        selected = [by_id[task_id] for task_id in args.task_id]
    else:
        selected = tasks[: args.limit] if args.limit else tasks
    dataset_info = {
        "repo_id": HF_DATASET,
        "requested_revision": args.dataset_revision,
        "resolved_revision": _resolved_revision(tasks_path),
        "task_count": len(tasks),
        "selected_task_count": len(selected),
        "training_allowed": False,
    }
    (run_dir / "dataset.json").write_text(
        json.dumps(dataset_info, indent=2) + "\n", encoding="utf-8"
    )

    def execute(task: dict[str, Any]) -> dict[str, Any]:
        world = worlds.get(str(task["world_id"]))
        if world is None:
            return {
                "status": "failed",
                "task_id": task["task_id"],
                "error": f"missing world {task['world_id']}",
            }
        return _run_task(
            task,
            world,
            source_root=source_root,
            run_dir=run_dir,
            cache_dir=cache_dir,
            dataset_revision=args.dataset_revision,
            environment_image=args.environment_image,
            claude_binary=Path(args.claude_binary).resolve(),
            model=args.model,
            anthropic_base_url=args.anthropic_base_url,
            grading_model=args.grading_model,
            grading_api_base=args.grading_api_base,
            timeout_seconds=args.timeout_seconds,
            max_turns=args.max_turns,
            cpus=args.task_cpus,
            memory=args.task_memory,
            retain_snapshots=not args.discard_snapshots_after_grading,
        )

    results_by_id: dict[str, dict[str, Any]] = {}
    pending = selected
    for _attempt in range(args.retries + 1):
        if not pending:
            break
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            attempt_results = list(pool.map(execute, pending))
        results_by_id.update({str(result.get("task_id")): result for result in attempt_results})
        failed_ids = {
            str(result.get("task_id"))
            for result in attempt_results
            if result.get("status") != "completed"
        }
        pending = [task for task in pending if str(task["task_id"]) in failed_ids]
    results = [results_by_id[str(task["task_id"])] for task in selected]
    completed = [result for result in results if result.get("status") == "completed"]
    scores = [
        float(result["score"])
        for result in completed
        if isinstance(result.get("score"), (int, float))
    ]
    summary = {
        "ok": len(completed) == len(selected),
        "selected": len(selected),
        "completed": len(completed),
        "failed": len(selected) - len(completed),
        "mean_final_score": sum(scores) / len(scores) if scores else None,
        "dataset": dataset_info,
        "results": results,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    raise SystemExit(0 if summary["ok"] else 1)


if __name__ == "__main__":
    main()
