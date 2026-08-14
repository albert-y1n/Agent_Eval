from __future__ import annotations

import json
import re
from pathlib import Path

from .schema import TrajectoryDocument


def write_trajectory(document: TrajectoryDocument, directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", document.task_id).strip("-") or "task"
    json_path = directory / f"{stem}.json"
    jsonl_path = directory / f"{stem}.jsonl"
    json_path.write_text(document.model_dump_json(indent=2, by_alias=True) + "\n", encoding="utf-8")
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for event in document.events:
            handle.write(event.model_dump_json(exclude_none=True, by_alias=True) + "\n")
    return json_path, jsonl_path


def read_trajectory(path: Path) -> TrajectoryDocument:
    return TrajectoryDocument.model_validate(json.loads(path.read_text(encoding="utf-8")))
