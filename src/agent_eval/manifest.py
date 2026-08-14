from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import EvalConfig
from .paths import RunPaths


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def docker_info() -> dict[str, Any]:
    result = subprocess.run(
        ["docker", "version", "--format", "{{json .}}"],
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        return {"available": False, "error": result.stderr.strip()}
    try:
        return {"available": True, "version": json.loads(result.stdout)}
    except json.JSONDecodeError:
        return {"available": True, "raw": result.stdout.strip()}


def base_manifest(
    config: EvalConfig,
    paths: RunPaths,
    *,
    source: dict[str, str],
    alignment: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema": "agent-eval.run-manifest.v1",
        "run_id": paths.run_id,
        "created_at": datetime.now(UTC).isoformat(),
        "config_path": str(paths.config_path),
        "config_sha256": config.digest(),
        "config": config.public_dict(),
        "source": source,
        "alignment": alignment,
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "docker": docker_info(),
        },
        "status": "created",
        "artifacts": {},
    }


def write_manifest(paths: RunPaths, manifest: dict[str, Any]) -> None:
    (paths.run_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_manifest(paths: RunPaths) -> dict[str, Any]:
    return json.loads((paths.run_dir / "manifest.json").read_text(encoding="utf-8"))
