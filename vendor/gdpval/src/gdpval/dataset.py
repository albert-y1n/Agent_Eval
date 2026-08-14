from __future__ import annotations

import json
import os
import re
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

import httpx

from .config import Config
from .trajectory import atomic_write_json, sha256_file, utc_now


EXPECTED_TASKS = 220
EXPECTED_PUBLIC_HUMAN_GOLD_TASKS = 185


@dataclass(frozen=True)
class Snapshot:
    role: str
    repo_id: str
    requested_revision: str
    resolved_revision: str
    path: Path


@dataclass(frozen=True)
class TaskRecord:
    task_id: str
    sector: str
    occupation: str
    prompt: str
    reference_files: tuple[str, ...]
    deliverable_files: tuple[str, ...] = ()
    rubric_pretty: str = ""
    rubric_json: str = ""
    raw: dict[str, Any] | None = None


def _slug(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in value)


def _require_pyarrow() -> Any:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required; run `uv sync`") from exc
    return pa, pq


def _require_hf() -> Any:
    try:
        from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    except ImportError as exc:
        raise RuntimeError("huggingface-hub is required; run `uv sync`") from exc
    return HfApi, hf_hub_download, snapshot_download


def _mirror_repo_files(endpoint: str, repo_id: str, revision: str) -> list[str]:
    """List a dataset tree while keeping pagination on the configured mirror.

    Some Hugging Face mirrors return a ``Link`` header whose next-page URL points back to
    huggingface.co. That host is unavailable in some environments even when the mirror works.
    """

    url = (
        f"{endpoint.rstrip('/')}/api/datasets/{repo_id}/tree/{revision}"
        "?recursive=true&expand=false&limit=1000"
    )
    files: list[str] = []
    with httpx.Client(timeout=httpx.Timeout(300.0, connect=30.0), follow_redirects=True) as client:
        while url:
            response = client.get(url)
            response.raise_for_status()
            page = response.json()
            if not isinstance(page, list):
                raise RuntimeError("Hugging Face tree API returned a non-list page")
            for item in page:
                if isinstance(item, dict) and item.get("type") == "file":
                    path = item.get("path")
                    if isinstance(path, str):
                        files.append(path)
            link = response.headers.get("link", "")
            match = re.search(r'<([^>]+)>;\s*rel="next"', link)
            if not match:
                break
            next_url = match.group(1)
            url = re.sub(r"^https://huggingface\.co", endpoint.rstrip("/"), next_url)
    return files


def _download_from_mirror(
    *,
    endpoint: str,
    repo_id: str,
    revision: str,
    destination: Path,
    patterns: list[str],
    hf_hub_download: Any,
) -> None:
    files = [
        path
        for path in _mirror_repo_files(endpoint, repo_id, revision)
        if any(fnmatch(path, pattern) for pattern in patterns)
    ]
    if not files:
        raise RuntimeError(f"no files matched {patterns!r} in {repo_id}@{revision}")

    def download(path: str) -> str:
        hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            filename=path,
            local_dir=destination,
            endpoint=endpoint,
        )
        return path

    completed = 0
    with ThreadPoolExecutor(max_workers=8) as executor:
        for _ in executor.map(download, files):
            completed += 1
            if completed == len(files) or completed % 25 == 0:
                print(f"mirror download: {completed}/{len(files)} files", flush=True)


def download_snapshot(
    *,
    repo_id: str,
    revision: str,
    role: str,
    data_root: Path,
    include_gold: bool,
) -> Snapshot:
    HfApi, hf_hub_download, snapshot_download = _require_hf()
    endpoint = os.environ.get("HF_ENDPOINT") or None
    api = HfApi(endpoint=endpoint)
    info = api.dataset_info(repo_id, revision=revision)
    resolved = str(info.sha)
    destination = data_root / "snapshots" / f"{role}-{_slug(resolved)}"
    manifest_path = destination / "snapshot_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("resolved_revision") == resolved:
            return Snapshot(role, repo_id, revision, resolved, destination)

    destination.mkdir(parents=True, exist_ok=True)
    patterns = ["README.md", "data/*.parquet", "reference_files/**"]
    if include_gold:
        patterns.append("deliverable_files/**")
    if endpoint and endpoint.rstrip("/") != "https://huggingface.co":
        _download_from_mirror(
            endpoint=endpoint,
            repo_id=repo_id,
            revision=resolved,
            destination=destination,
            patterns=patterns,
            hf_hub_download=hf_hub_download,
        )
    else:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=resolved,
            local_dir=destination,
            allow_patterns=patterns,
            endpoint=endpoint,
        )
    atomic_write_json(
        manifest_path,
        {
            "role": role,
            "repo_id": repo_id,
            "requested_revision": revision,
            "resolved_revision": resolved,
            "downloaded_at": utc_now(),
            "allow_patterns": patterns,
        },
    )
    return Snapshot(role, repo_id, revision, resolved, destination)


def download_all(config: Config, project_root: Path) -> dict[str, Snapshot]:
    data_root = project_root / "data"
    generation = download_snapshot(
        repo_id=config.dataset.repo_id,
        revision=config.dataset.generation_revision,
        role="generation",
        data_root=data_root,
        include_gold=False,
    )
    grading = download_snapshot(
        repo_id=config.dataset.repo_id,
        revision=config.dataset.grading_revision,
        role="grading",
        data_root=data_root,
        include_gold=True,
    )
    atomic_write_json(
        data_root / "active_snapshots.json",
        {
            "generation": snapshot_dict(generation, project_root),
            "grading": snapshot_dict(grading, project_root),
        },
    )
    return {"generation": generation, "grading": grading}


def snapshot_dict(snapshot: Snapshot, project_root: Path | None = None) -> dict[str, str]:
    path = snapshot.path
    if project_root is not None:
        try:
            path = path.relative_to(project_root)
        except ValueError:
            pass
    return {
        "role": snapshot.role,
        "repo_id": snapshot.repo_id,
        "requested_revision": snapshot.requested_revision,
        "resolved_revision": snapshot.resolved_revision,
        "path": str(path),
    }


def load_active_snapshots(project_root: Path) -> dict[str, Snapshot]:
    manifest_path = project_root / "data" / "active_snapshots.json"
    if not manifest_path.exists():
        raise RuntimeError("dataset is not downloaded; run `gdpval download` first")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    result: dict[str, Snapshot] = {}
    for role in ("generation", "grading"):
        value = raw[role]
        path = Path(value["path"])
        if not path.is_absolute():
            path = project_root / path
        if not path.exists():
            raise RuntimeError(f"missing {role} snapshot at {path}; rerun `gdpval download`")
        result[role] = Snapshot(
            role=value["role"],
            repo_id=value["repo_id"],
            requested_revision=value["requested_revision"],
            resolved_revision=value["resolved_revision"],
            path=path,
        )
    return result


def load_rows(snapshot: Snapshot, split: str = "train") -> list[dict[str, Any]]:
    pa, pq = _require_pyarrow()
    parts = sorted((snapshot.path / "data").glob(f"{split}-*.parquet"))
    if not parts:
        # Some generated dataset packages contain a single split parquet without shards.
        parts = sorted((snapshot.path / "data").glob("*.parquet"))
    if not parts:
        raise RuntimeError(f"no parquet data found in {snapshot.path / 'data'}")
    tables = [pq.read_table(part) for part in parts]
    table = pa.concat_tables(tables, promote_options="default") if len(tables) > 1 else tables[0]
    return table.to_pylist()


def task_records(snapshot: Snapshot, split: str = "train") -> list[TaskRecord]:
    records: list[TaskRecord] = []
    seen: set[str] = set()
    for row in load_rows(snapshot, split):
        task_id = str(row["task_id"])
        if task_id in seen:
            raise ValueError(f"duplicate task_id in dataset: {task_id}")
        seen.add(task_id)
        records.append(
            TaskRecord(
                task_id=task_id,
                sector=str(row.get("sector", "")),
                occupation=str(row.get("occupation", "")),
                prompt=str(row["prompt"]),
                reference_files=tuple(row.get("reference_files") or ()),
                deliverable_files=tuple(row.get("deliverable_files") or ()),
                rubric_pretty=str(row.get("rubric_pretty") or ""),
                rubric_json=str(row.get("rubric_json") or ""),
                raw=row,
            )
        )
    return records


def validate_generation_dataset(records: list[TaskRecord]) -> None:
    if len(records) != EXPECTED_TASKS:
        raise ValueError(f"expected {EXPECTED_TASKS} GDPval tasks, found {len(records)}")
    sectors = {record.sector for record in records}
    occupations = {record.occupation for record in records}
    if len(sectors) != 9:
        raise ValueError(f"expected 9 sectors, found {len(sectors)}")
    if len(occupations) != 44:
        raise ValueError(f"expected 44 occupations, found {len(occupations)}")
    leaked = [
        record.task_id
        for record in records
        if record.deliverable_files
        or record.rubric_pretty.strip()
        or record.rubric_json.strip()
    ]
    if leaked:
        raise ValueError(
            "generation snapshot contains grading-only fields for "
            f"{len(leaked)} tasks"
        )


def validate_grading_dataset(records: list[TaskRecord]) -> dict[str, int]:
    if len(records) != EXPECTED_TASKS:
        raise ValueError(f"expected {EXPECTED_TASKS} grading tasks, found {len(records)}")
    rubric_items = 0
    for record in records:
        if not record.rubric_pretty.strip() or not record.rubric_json.strip():
            raise ValueError(f"grading task has no public rubric: {record.task_id}")
        try:
            items = json.loads(record.rubric_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid rubric_json for task {record.task_id}: {exc}") from exc
        if not isinstance(items, list) or not items:
            raise ValueError(f"rubric_json is not a non-empty list for task {record.task_id}")
        seen: set[str] = set()
        for item in items:
            if not isinstance(item, dict):
                raise ValueError(f"rubric item is not an object for task {record.task_id}")
            item_id = item.get("rubric_item_id")
            criterion = item.get("criterion")
            score = item.get("score")
            if not isinstance(item_id, str) or not item_id:
                raise ValueError(f"rubric item has no ID for task {record.task_id}")
            if item_id in seen:
                raise ValueError(
                    f"duplicate rubric_item_id {item_id} for task {record.task_id}"
                )
            seen.add(item_id)
            if not isinstance(criterion, str) or not criterion.strip():
                raise ValueError(f"rubric item {item_id} has no criterion")
            if not isinstance(score, (int, float)) or isinstance(score, bool):
                raise ValueError(f"rubric item {item_id} has a non-numeric score")
        rubric_items += len(items)
    public_gold = sum(bool(record.deliverable_files) for record in records)
    if public_gold != EXPECTED_PUBLIC_HUMAN_GOLD_TASKS:
        raise ValueError(
            "pinned grading snapshot should contain public human deliverables for "
            f"{EXPECTED_PUBLIC_HUMAN_GOLD_TASKS} tasks, found {public_gold}"
        )
    return {
        "tasks": len(records),
        "rubric_items": rubric_items,
        "tasks_with_public_human_gold": public_gold,
        "tasks_without_public_human_gold": len(records) - public_gold,
    }


def reference_snapshot_compatibility(
    generation_snapshot: Snapshot,
    grading_snapshot: Snapshot,
    split: str = "train",
) -> dict[str, Any]:
    """Describe v1-generation versus v2-public-rubric reference-file drift.

    Generation and all judging use the v1 files so each candidate is assessed against the
    exact context it received. The v2 snapshot is used only for public rubrics and available
    task-writer deliverables.
    """

    generation = task_records(generation_snapshot, split)
    grading = task_records(grading_snapshot, split)
    pairs = join_generation_and_grading(generation, grading)
    categories: Counter[str] = Counter()
    changed_content_task_ids: list[str] = []
    for generation_task, grading_task in pairs:
        generation_files = [
            (
                Path(path).name,
                sha256_file(generation_snapshot.path / path),
                path,
            )
            for path in generation_task.reference_files
        ]
        grading_files = [
            (
                Path(path).name,
                sha256_file(grading_snapshot.path / path),
                path,
            )
            for path in grading_task.reference_files
        ]
        generation_hashes = [item[1] for item in generation_files]
        grading_hashes = [item[1] for item in grading_files]
        if (
            generation_task.reference_files == grading_task.reference_files
            and generation_hashes == grading_hashes
        ):
            category = "exact"
        elif {
            item[0]: item[1] for item in generation_files
        } == {item[0]: item[1] for item in grading_files}:
            category = "storage_path_or_order_only"
        elif Counter(generation_hashes) == Counter(grading_hashes):
            category = "filename_only"
        else:
            category = "content_set_changed"
            changed_content_task_ids.append(generation_task.task_id)
        categories[category] += 1
    return {
        "tasks": len(pairs),
        "categories": dict(sorted(categories.items())),
        "content_set_changed_task_ids": changed_content_task_ids,
        "judge_reference_source": "generation_snapshot",
        "note": (
            "The v2 rubric/deliverable release changes the reference-file content set for "
            "some tasks. Generation and judging therefore both mount the pinned v1 reference "
            "files; v2 supplies only public rubrics and available human deliverables."
        ),
    }


def _safe_relative(path: str, required_prefix: str) -> PurePosixPath:
    value = PurePosixPath(path)
    if value.is_absolute() or ".." in value.parts:
        raise ValueError(f"unsafe dataset path: {path!r}")
    if not value.parts or value.parts[0] != required_prefix:
        raise ValueError(f"expected {required_prefix}/... path, got {path!r}")
    return value


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def stage_files(
    snapshot: Snapshot,
    dataset_paths: Iterable[str],
    destination: Path,
    *,
    prefix: str,
    flatten_hash_directory: bool,
) -> list[dict[str, Any]]:
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    manifest: list[dict[str, Any]] = []
    used: set[str] = set()
    for raw_path in dataset_paths:
        relative = _safe_relative(raw_path, prefix)
        source = snapshot.path.joinpath(*relative.parts)
        if not source.is_file():
            raise FileNotFoundError(f"dataset file not found: {source}")
        output_relative = Path(relative.name) if flatten_hash_directory else Path(*relative.parts[1:])
        normalized = output_relative.as_posix().casefold()
        if normalized in used:
            raise ValueError(
                f"filename collision while staging task files: {output_relative}; "
                "the paper-compatible adapter flattens hash directories"
            )
        used.add(normalized)
        target = destination / output_relative
        _link_or_copy(source, target)
        manifest.append(
            {
                "dataset_path": raw_path,
                "staged_path": output_relative.as_posix(),
                "bytes": source.stat().st_size,
                "sha256": sha256_file(source),
            }
        )
    return manifest


def join_generation_and_grading(
    generation: list[TaskRecord], grading: list[TaskRecord]
) -> list[tuple[TaskRecord, TaskRecord]]:
    grading_by_id = {record.task_id: record for record in grading}
    pairs: list[tuple[TaskRecord, TaskRecord]] = []
    for record in generation:
        gold = grading_by_id.get(record.task_id)
        if gold is None:
            raise ValueError(f"grading snapshot missing task_id {record.task_id}")
        if record.prompt != gold.prompt:
            raise ValueError(f"prompt changed between generation and grading snapshots: {record.task_id}")
        pairs.append((record, gold))
    return pairs
