from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from .config import SourceSpec

_LOCAL_COPY_IGNORES = shutil.ignore_patterns(
    ".git",
    ".venv",
    ".env",
    "__pycache__",
    "data",
    "runs",
    ".pytest_cache",
    ".ruff_cache",
)


def _run_git(args: list[str], cwd: Path | None = None) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result.stdout.strip()


def _materialize_git_worktree(
    cache: Path,
    worktree: Path,
    commit: str,
    marker: Path,
    sparse_paths: list[str],
) -> None:
    current = json.loads(marker.read_text()) if marker.exists() else {}
    if worktree.is_dir() and current.get("commit") == commit:
        return
    if worktree.exists():
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(worktree)],
            cwd=cache,
            text=True,
            capture_output=True,
            check=False,
        )
        if worktree.exists():
            shutil.rmtree(worktree)
    result = subprocess.run(
        [
            "git",
            "worktree",
            "add",
            "--detach",
            "--no-checkout",
            str(worktree),
            commit,
        ],
        cwd=cache,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    if sparse_paths:
        _run_git(["sparse-checkout", "init", "--cone"], cwd=worktree)
        _run_git(["sparse-checkout", "set", *sparse_paths], cwd=worktree)
    _run_git(["checkout", "--detach", commit], cwd=worktree)
    marker.write_text(json.dumps({"kind": "git", "commit": commit}, indent=2) + "\n")


def _materialize_local_copy(cache: Path, worktree: Path, revision: str, marker: Path) -> None:
    current = json.loads(marker.read_text()) if marker.exists() else {}
    if worktree.is_dir() and current.get("revision") == revision:
        return
    if worktree.exists():
        shutil.rmtree(worktree)
    shutil.copytree(cache, worktree, ignore=_LOCAL_COPY_IGNORES)
    marker.write_text(json.dumps({"kind": "local_copy", "revision": revision}, indent=2) + "\n")


def prepare_source(
    spec: SourceSpec,
    destination: Path,
    *,
    worktree: Path,
    marker: Path,
    base_dir: Path,
) -> dict[str, str]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if spec.kind == "git":
        if not destination.exists():
            _run_git(
                ["clone", "--filter=blob:none", "--no-checkout", str(spec.url), str(destination)]
            )
        revision_present = (
            subprocess.run(
                ["git", "cat-file", "-e", f"{spec.revision}^{{commit}}"],
                cwd=destination,
                text=True,
                capture_output=True,
                check=False,
            ).returncode
            == 0
        )
        if not revision_present:
            _run_git(["fetch", "--depth", "1", "origin", spec.revision], cwd=destination)
        if spec.sparse_paths:
            _run_git(["sparse-checkout", "init", "--cone"], cwd=destination)
            _run_git(["sparse-checkout", "set", *spec.sparse_paths], cwd=destination)
        _run_git(
            ["checkout", "--detach", spec.revision if revision_present else "FETCH_HEAD"],
            cwd=destination,
        )
        commit = _run_git(["rev-parse", "HEAD"], cwd=destination)
        dirty = _run_git(["status", "--porcelain"], cwd=destination)
        if dirty:
            raise RuntimeError(f"managed source is dirty: {destination}")
        _materialize_git_worktree(
            destination,
            worktree,
            commit,
            marker,
            spec.sparse_paths,
        )
        info = {"kind": "git", "revision": spec.revision, "commit": commit, "url": str(spec.url)}
    else:
        source = Path(str(spec.local_path))
        if not source.is_absolute():
            source = (base_dir / source).resolve()
        if not source.is_dir():
            raise FileNotFoundError(source)
        source_marker = destination / ".agent-eval-source.json"
        current = json.loads(source_marker.read_text()) if source_marker.exists() else {}
        if current.get("revision") != spec.revision:
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(source, destination, ignore=_LOCAL_COPY_IGNORES)
            source_marker.write_text(json.dumps({"revision": spec.revision}, indent=2) + "\n")
        _materialize_local_copy(destination, worktree, spec.revision, marker)
        info = {
            "kind": "local_copy",
            "revision": spec.revision,
            "source": str(source),
        }
    if spec.subdirectory:
        selected = worktree / spec.subdirectory
        if not selected.is_dir():
            raise FileNotFoundError(selected)
        info["selected_path"] = str(selected)
    else:
        info["selected_path"] = str(worktree)
    info["cache_path"] = str(destination)
    info["worktree_path"] = str(worktree)
    return info
