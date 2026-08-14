from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from .trajectory import atomic_write_json, read_trajectory, sha256_file, utc_now


def build_trajectory_index(run_dir: Path) -> Path:
    report_dir = run_dir / "reports"
    report_dir.mkdir(exist_ok=True)
    output = report_dir / "trajectory_index.jsonl"
    rows: list[dict[str, Any]] = []
    for path in sorted(run_dir.rglob("trajectory.jsonl")):
        events = read_trajectory(path)
        types: dict[str, int] = {}
        for event in events:
            event_type = str(event.get("type", "unknown"))
            types[event_type] = types.get(event_type, 0) + 1
        relative = path.relative_to(run_dir)
        parts = relative.parts
        phase = "grading" if parts and parts[0] == "grading" else "generation"
        task_id = None
        replicate = None
        repeat = None
        if phase == "generation" and len(parts) >= 5:
            replicate = int(parts[0].split("_")[1])
            task_id = parts[2]
        elif phase == "grading" and len(parts) >= 7:
            replicate = int(parts[2].split("_")[1])
            task_id = parts[3]
            repeat = int(parts[4].split("_")[1])
        row = {
            "run_id": run_dir.name,
            "phase": phase,
            "task_id": task_id,
            "replicate": replicate,
            "repeat": repeat,
            "path": relative.as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "events": len(events),
            "event_types": types,
            "first_timestamp": events[0].get("timestamp") if events else None,
            "last_timestamp": events[-1].get("timestamp") if events else None,
        }
        rows.append(row)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "created_at": utc_now(),
        "run_id": run_dir.name,
        "trajectories": len(rows),
        "generation": sum(row["phase"] == "generation" for row in rows),
        "grading": sum(row["phase"] == "grading" for row in rows),
        "index_path": output.relative_to(run_dir).as_posix(),
        "index_sha256": sha256_file(output),
    }
    atomic_write_json(report_dir / "trajectory_summary.json", summary)
    return output


def audit_trajectories(run_dir: Path) -> dict[str, Any]:
    failures: list[str] = []
    checked = 0
    response_models: Counter[str] = Counter()
    manifest_path = run_dir / "run_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )
    config = manifest.get("config") if isinstance(manifest, dict) else {}
    model_config = config.get("model", {}) if isinstance(config, dict) else {}
    agent_config = config.get("agent", {}) if isinstance(config, dict) else {}
    grading_config = config.get("grading", {}) if isinstance(config, dict) else {}
    expected_model = model_config.get("model")
    expected_generation_effort = model_config.get("reasoning_effort")
    expected_grading_effort = grading_config.get("reasoning_effort")
    secret = os.environ.get(str(model_config.get("api_key_env", "")), "")

    for path in sorted(run_dir.rglob("trajectory.jsonl")):
        checked += 1
        events = read_trajectory(path)
        expected = list(range(1, len(events) + 1))
        actual = [event.get("sequence") for event in events]
        if actual != expected:
            failures.append(f"{path}: non-contiguous sequence numbers")
        relative = path.relative_to(run_dir)
        phase = "grading" if relative.parts and relative.parts[0] == "grading" else "generation"
        event_types = [str(event.get("type")) for event in events]
        status_path = path.parent / "status.json"
        status = (
            json.loads(status_path.read_text(encoding="utf-8"))
            if status_path.is_file()
            else {}
        )
        if status.get("status") == "completed":
            required_complete = "judge_complete" if phase == "grading" else "agent_complete"
            if required_complete not in event_types:
                failures.append(f"{path}: completed status without {required_complete}")
            if "sandbox_start" not in event_types or "sandbox_stop" not in event_types:
                failures.append(f"{path}: completed status without complete sandbox lifecycle")

        requests = [event for event in events if event.get("type") == "model_request"]
        responses = [event for event in events if event.get("type") == "model_response"]
        if status.get("status") == "completed" and len(requests) != len(responses):
            failures.append(
                f"{path}: completed trajectory has {len(requests)} requests and "
                f"{len(responses)} responses"
            )
        if status.get("status") == "completed" and [
            event.get("turn") for event in requests
        ] != [event.get("turn") for event in responses]:
            failures.append(f"{path}: model request/response turns do not pair")
        expected_effort = (
            expected_grading_effort if phase == "grading" else expected_generation_effort
        )
        for event in requests:
            payload = event.get("payload")
            if not isinstance(payload, dict):
                failures.append(f"{path}: model_request has no payload")
                continue
            if expected_model and payload.get("model") != expected_model:
                failures.append(f"{path}: model_request uses unexpected model")
            reasoning = payload.get("reasoning")
            if not isinstance(reasoning, dict) or reasoning.get("effort") != expected_effort:
                failures.append(f"{path}: model_request uses unexpected reasoning effort")
            if payload.get("temperature") != model_config.get("temperature"):
                failures.append(f"{path}: model_request uses unexpected temperature")
            if payload.get("top_p") != model_config.get("top_p"):
                failures.append(f"{path}: model_request uses unexpected top_p")
            if payload.get("store") is not False:
                failures.append(f"{path}: model_request does not set store=false")
            tools = payload.get("tools") or []
            names = {
                str(tool.get("name") or tool.get("type"))
                for tool in tools
                if isinstance(tool, dict)
            }
            if phase == "generation":
                expected_tools = {"bash", "python"}
                if agent_config.get("enable_web_search"):
                    expected_tools.add("web_search")
            else:
                expected_tools = {"shell", "submit_grade"}
                if grading_config.get("enable_web_search"):
                    expected_tools.add("web_search")
            if names != expected_tools:
                failures.append(
                    f"{path}: model_request tool set {sorted(names)} != {sorted(expected_tools)}"
                )

        for event in responses:
            body = event.get("response")
            if not isinstance(body, dict):
                failures.append(f"{path}: model_response has no response object")
                continue
            response_model = body.get("model")
            if not isinstance(response_model, str) or not response_model:
                failures.append(f"{path}: model_response has no model identifier")
                continue
            response_models[response_model] += 1
            if expected_model and not (
                response_model == expected_model
                or response_model.startswith(f"{expected_model}-")
            ):
                failures.append(
                    f"{path}: response model {response_model!r} does not match "
                    f"requested alias {expected_model!r}"
                )

        starts = {
            str(event.get("tool_call_id")): event
            for event in events
            if event.get("type") == "tool_start"
        }
        ends = {
            str(event.get("tool_call_id")): event
            for event in events
            if event.get("type") == "tool_end"
        }
        if status.get("status") == "completed" and set(starts) != set(ends):
            failures.append(f"{path}: tool start/end IDs do not match")
        for tool_id, event in starts.items():
            if event.get("model_call_id") is None:
                failures.append(f"{path}: tool {tool_id} lacks model_call_id")

        secret_bytes = secret.encode("utf-8") if secret else b""
        if secret_bytes and secret_bytes in path.read_bytes():
            failures.append(f"{path}: API secret leaked into trajectory")
        for event in events:
            for key in ("artifact", "stdout_artifact", "stderr_artifact"):
                artifact = event.get(key)
                if not isinstance(artifact, dict):
                    continue
                relative = artifact.get("path")
                expected_hash = artifact.get("sha256")
                if not isinstance(relative, str):
                    failures.append(f"{path}: malformed {key}")
                    continue
                artifact_path = path.parent / relative
                if not artifact_path.is_file():
                    failures.append(f"{path}: missing artifact {relative}")
                elif expected_hash and sha256_file(artifact_path) != expected_hash:
                    failures.append(f"{path}: hash mismatch for {relative}")
                elif secret_bytes and secret_bytes in artifact_path.read_bytes():
                    failures.append(f"{path}: API secret leaked into artifact {relative}")
    return {
        "checked": checked,
        "response_models": dict(sorted(response_models.items())),
        "failures": failures,
        "ok": not failures,
    }
