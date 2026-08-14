from __future__ import annotations

import fcntl
import json
import os
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import EvalConfig
from .manifest import base_manifest, load_manifest, write_manifest
from .paths import RunPaths
from .registry import create_adapter
from .sources import prepare_source
from .trajectory.audit import audit_trajectory, write_audit
from .trajectory.io import write_trajectory
from .trajectory.review import write_review
from .trajectory.sft import write_sft


def _check_api_key(config: EvalConfig) -> None:
    if not os.environ.get(config.model.api_key_env):
        raise RuntimeError(f"missing required environment variable: {config.model.api_key_env}")


@contextmanager
def _run_lock(run_dir: Path):
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / ".agent-eval.lock"
    with path.open("w", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"run is already active: {run_dir.name}") from exc
        handle.write(f"pid={os.getpid()}\n")
        handle.flush()
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _synchronize_manifest_config(config: EvalConfig, paths: RunPaths) -> None:
    manifest_path = paths.run_dir / "manifest.json"
    if not manifest_path.exists():
        return
    manifest = load_manifest(paths)
    digest = config.digest()
    if manifest.get("config_sha256") == digest:
        if manifest.get("status") != "completed":
            alignment = create_adapter(config, paths).alignment_contract()
            if manifest.get("alignment") != alignment:
                manifest["alignment"] = alignment
                write_manifest(paths, manifest)
        return
    if manifest.get("status") == "completed":
        raise RuntimeError(
            f"refusing to reuse completed run id {paths.run_id!r} with a changed config"
        )
    history = manifest.setdefault("config_history", [])
    history.append(
        {
            "config_sha256": manifest.get("config_sha256"),
            "config": manifest.get("config"),
            "replaced_at": datetime.now(UTC).isoformat(),
        }
    )
    adapter = create_adapter(config, paths)
    manifest["config_path"] = str(paths.config_path)
    manifest["config_sha256"] = digest
    manifest["config"] = config.public_dict()
    manifest["alignment"] = adapter.alignment_contract()
    manifest["status"] = "created"
    manifest.pop("result", None)
    manifest.pop("error", None)
    write_manifest(paths, manifest)


def prepare(config: EvalConfig, paths: RunPaths) -> dict[str, Any]:
    paths.ensure()
    source = prepare_source(
        config.benchmark.source,
        paths.source_dir,
        worktree=paths.work_dir,
        marker=paths.run_dir / "source-worktree.json",
        base_dir=paths.config_path.parent,
    )
    adapter = create_adapter(config, paths)
    manifest = base_manifest(
        config,
        paths,
        source=source,
        alignment=adapter.alignment_contract(),
    )
    write_manifest(paths, manifest)
    return manifest


def doctor(config: EvalConfig, paths: RunPaths) -> dict[str, Any]:
    _check_api_key(config)
    if not (paths.run_dir / "manifest.json").exists():
        prepare(config, paths)
    _synchronize_manifest_config(config, paths)
    adapter = create_adapter(config, paths)
    report = adapter.doctor()
    path = paths.run_dir / "doctor.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if not report.get("ok"):
        raise RuntimeError(f"doctor failed; inspect {path}")
    return report


def normalize(config: EvalConfig, paths: RunPaths) -> list[dict[str, Any]]:
    adapter = create_adapter(config, paths)
    documents = adapter.normalize()
    records: list[dict[str, Any]] = []
    for document in documents:
        json_path, jsonl_path = write_trajectory(document, paths.trajectory_dir)
        sft_path = None
        if config.execution.export_sft and document.training_allowed:
            sft_path = write_sft(document, paths.sft_dir)
        review_path = write_review(document, paths.review_dir)
        audit_report = audit_trajectory(document) if config.execution.audit else None
        audit_path = write_audit(document, paths.review_dir) if audit_report is not None else None
        records.append(
            {
                "task_id": document.task_id,
                "trajectory_json": str(json_path),
                "trajectory_jsonl": str(jsonl_path),
                "sft": str(sft_path) if sft_path else None,
                "review": str(review_path),
                "audit": str(audit_path) if audit_path else None,
                "audit_ok": audit_report.get("ok") if audit_report else None,
            }
        )
    index_path = paths.run_dir / "trajectory_index.json"
    index_path.write_text(json.dumps(records, indent=2) + "\n")
    return records


def _run_locked(config: EvalConfig, paths: RunPaths) -> dict[str, Any]:
    _check_api_key(config)
    if not (paths.run_dir / "manifest.json").exists():
        prepare(config, paths)
    _synchronize_manifest_config(config, paths)
    doctor_report = doctor(config, paths)
    adapter = create_adapter(config, paths)
    manifest = load_manifest(paths)
    manifest["status"] = "running"
    manifest["started_at"] = datetime.now(UTC).isoformat()
    manifest.pop("error", None)
    write_manifest(paths, manifest)
    try:
        result = adapter.run()
        records = (
            normalize(config, paths)
            if result.get("ok") and config.execution.normalize_trajectory
            else []
        )
        if records and config.execution.audit:
            failed_audits = [record["task_id"] for record in records if not record["audit_ok"]]
            result["trajectory_audit"] = {
                "count": len(records),
                "all_ok": not failed_audits,
                "failed_task_ids": failed_audits,
            }
            if failed_audits:
                result["ok"] = False
        manifest = load_manifest(paths)
        manifest["status"] = "completed" if result.get("ok") else "failed"
        manifest["finished_at"] = datetime.now(UTC).isoformat()
        manifest["doctor"] = doctor_report
        manifest["result"] = result
        manifest.pop("error", None)
        if records:
            manifest["artifacts"]["trajectory_index"] = str(paths.run_dir / "trajectory_index.json")
        write_manifest(paths, manifest)
        return manifest
    except BaseException as exc:
        manifest = load_manifest(paths)
        manifest["status"] = "failed"
        manifest["finished_at"] = datetime.now(UTC).isoformat()
        manifest["doctor"] = doctor_report
        manifest["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
        }
        write_manifest(paths, manifest)
        raise


def run(config: EvalConfig, paths: RunPaths) -> dict[str, Any]:
    with _run_lock(paths.run_dir):
        return _run_locked(config, paths)
