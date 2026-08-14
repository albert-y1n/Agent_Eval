from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .config import EvalConfig


@dataclass(frozen=True)
class RunPaths:
    project_root: Path
    config_path: Path
    run_id: str
    run_dir: Path
    raw_dir: Path
    trajectory_dir: Path
    sft_dir: Path
    review_dir: Path
    source_dir: Path
    work_dir: Path
    cache_dir: Path

    @classmethod
    def from_config(cls, config: EvalConfig, config_path: Path) -> RunPaths:
        project_root = Path(__file__).resolve().parents[2]
        output_root = Path(config.execution.output_root)
        if not output_root.is_absolute():
            output_root = project_root / output_root
        cache_root = Path(config.execution.cache_root)
        if not cache_root.is_absolute():
            cache_root = project_root / cache_root
        run_id = config.resolved_run_id()
        run_dir = output_root / run_id
        revision_slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", config.benchmark.source.revision)
        revision_slug = revision_slug.strip("-")[:96] or "source"
        return cls(
            project_root=project_root,
            config_path=config_path,
            run_id=run_id,
            run_dir=run_dir,
            raw_dir=run_dir / "raw",
            trajectory_dir=run_dir / "trajectories",
            sft_dir=run_dir / "sft",
            review_dir=run_dir / "review",
            source_dir=cache_root / "sources" / config.benchmark.adapter / revision_slug,
            work_dir=run_dir / "workspace",
            cache_dir=cache_root,
        )

    def ensure(self) -> None:
        for path in (
            self.run_dir,
            self.raw_dir,
            self.trajectory_dir,
            self.sft_dir,
            self.review_dir,
            self.cache_dir / "sources",
        ):
            path.mkdir(parents=True, exist_ok=True)
