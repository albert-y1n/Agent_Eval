from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


class TrajectoryWriter:
    """Append-only, fsync-backed JSONL trajectory writer.

    Raw model responses and complete tool stdout/stderr are retained. Authorization
    headers are never passed to this class, so the API key cannot enter a trajectory.
    """

    def __init__(self, task_dir: Path) -> None:
        self.task_dir = task_dir
        self.task_dir.mkdir(parents=True, exist_ok=True)
        self.path = task_dir / "trajectory.jsonl"
        self.artifacts = task_dir / "trajectory_artifacts"
        self.artifacts.mkdir(exist_ok=True)
        self._lock = threading.Lock()
        self._sequence = self._recover_sequence()

    def _recover_sequence(self) -> int:
        if not self.path.exists():
            return 0
        count = 0
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    count += 1
        return count

    def append(self, event_type: str, **payload: Any) -> dict[str, Any]:
        with self._lock:
            self._sequence += 1
            event = {
                "sequence": self._sequence,
                "timestamp": utc_now(),
                "type": event_type,
                **payload,
            }
            encoded = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(encoded + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            return event

    def save_text_artifact(self, relative_name: str, text: str) -> dict[str, Any]:
        path = self.artifacts / relative_name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", errors="surrogateescape")
        data = path.read_bytes()
        return {
            "path": str(path.relative_to(self.task_dir)),
            "bytes": len(data),
            "sha256": sha256_bytes(data),
        }

    def save_json_artifact(self, relative_name: str, value: Any) -> dict[str, Any]:
        path = self.artifacts / relative_name
        path.parent.mkdir(parents=True, exist_ok=True)
        data = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        path.write_bytes(data)
        return {
            "path": str(path.relative_to(self.task_dir)),
            "bytes": len(data),
            "sha256": sha256_bytes(data),
        }


def read_trajectory(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc
    return events
