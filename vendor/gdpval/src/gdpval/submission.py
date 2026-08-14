from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

from .config import Config
from .dataset import Snapshot, load_rows
from .run import latest_successful_attempt
from .trajectory import atomic_write_json, sha256_file, utc_now


def _require_pyarrow() -> Any:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required; run `uv sync`") from exc
    return pa, pq


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _task_attempts(run_dir: Path, replicate: int) -> dict[str, Path]:
    result: dict[str, Path] = {}
    tasks_dir = run_dir / f"replicate_{replicate:03d}" / "tasks"
    if not tasks_dir.is_dir():
        return result
    for task_root in tasks_dir.iterdir():
        if not task_root.is_dir():
            continue
        attempt = latest_successful_attempt(task_root)
        if attempt is not None:
            result[task_root.name] = attempt
    return result


def export_replicate_submission(
    *,
    run_dir: Path,
    replicate: int,
    generation_snapshot: Snapshot,
    config: Config,
) -> Path:
    pa, pq = _require_pyarrow()
    rows = load_rows(generation_snapshot, config.dataset.split)
    attempts = _task_attempts(run_dir, replicate)
    output_dir = run_dir / "submissions" / f"replicate_{replicate:03d}"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    (output_dir / "data").mkdir(parents=True)
    deliverable_root = output_dir / "deliverable_files"
    deliverable_root.mkdir()
    output_rows: list[dict[str, Any]] = []
    file_manifest: list[dict[str, Any]] = []
    completed = 0

    for source_row in rows:
        row = dict(source_row)
        task_id = str(row["task_id"])
        attempt = attempts.get(task_id)
        deliverable_text = ""
        deliverable_files: list[str] = []
        if attempt is not None:
            final_path = attempt / "final.txt"
            if final_path.exists():
                deliverable_text = final_path.read_text(encoding="utf-8")
            source_dir = attempt / "deliverable_files"
            if source_dir.is_dir():
                for source in sorted(source_dir.rglob("*")):
                    if source.is_dir():
                        continue
                    if source.is_symlink() or not source.is_file():
                        raise ValueError(f"unsafe deliverable in {source_dir}: {source}")
                    relative = source.relative_to(source_dir)
                    destination = deliverable_root / task_id / relative
                    _link_or_copy(source, destination)
                    dataset_path = (
                        Path("deliverable_files") / task_id / relative
                    ).as_posix()
                    deliverable_files.append(dataset_path)
                    file_manifest.append(
                        {
                            "task_id": task_id,
                            "path": dataset_path,
                            "bytes": source.stat().st_size,
                            "sha256": sha256_file(source),
                        }
                    )
            completed += 1

        # The historical OpenAI submission schema expects candidate outputs in these
        # two columns. Any gold-deliverable URL columns are removed defensively.
        row["deliverable_text"] = deliverable_text
        row["deliverable_files"] = deliverable_files
        row.pop("deliverable_file_urls", None)
        row.pop("deliverable_file_hf_uris", None)
        row.pop("rubric_pretty", None)
        row.pop("rubric_json", None)
        output_rows.append(row)

    table = pa.Table.from_pylist(output_rows)
    files_index = table.schema.get_field_index("deliverable_files")
    files_array = pa.array(
        [row["deliverable_files"] for row in output_rows], type=pa.list_(pa.string())
    )
    if files_index >= 0:
        table = table.set_column(files_index, "deliverable_files", files_array)
    text_index = table.schema.get_field_index("deliverable_text")
    text_array = pa.array([row["deliverable_text"] for row in output_rows], type=pa.string())
    if text_index >= 0:
        table = table.set_column(text_index, "deliverable_text", text_array)
    parquet_path = output_dir / "data" / "train-00000-of-00001.parquet"
    pq.write_table(table, parquet_path, compression="zstd")
    complete = completed == len(rows)
    manifest = {
        "created_at": utc_now(),
        "run_id": run_dir.name,
        "replicate": replicate,
        "dataset_repo": generation_snapshot.repo_id,
        "dataset_revision": generation_snapshot.resolved_revision,
        "model": config.model.model,
        "profile": config.agent.profile,
        "rows": len(rows),
        "completed_rows": completed,
        "complete_220_task_submission": complete and len(rows) == 220,
        "parquet_sha256": sha256_file(parquet_path),
        "deliverable_files": file_manifest,
    }
    atomic_write_json(output_dir / "submission_manifest.json", manifest)
    readme = f"""---
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
---
# GDPval submission: {run_dir.name}, replicate {replicate}

- Model: `{config.model.model}`
- Generation profile: `{config.agent.profile}`
- Source dataset revision: `{generation_snapshot.resolved_revision}`
- Completed tasks: {completed}/{len(rows)}
- Complete official 220-task package: {str(manifest['complete_220_task_submission']).lower()}

This package stores candidate `deliverable_text` and `deliverable_files` in the schema
used by the public GDPval adapter. Full model/tool trajectories remain in the parent run
directory and are intentionally not uploaded with the submission.
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")
    return output_dir


def export_all_submissions(
    *,
    run_dir: Path,
    generation_snapshot: Snapshot,
    config: Config,
) -> list[Path]:
    return [
        export_replicate_submission(
            run_dir=run_dir,
            replicate=replicate,
            generation_snapshot=generation_snapshot,
            config=config,
        )
        for replicate in range(1, config.agent.replicates + 1)
    ]
