from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from ..config import EvalConfig
from ..paths import RunPaths
from ..trajectory.schema import TrajectoryDocument


class BenchmarkAdapter(ABC):
    name: str

    def __init__(self, config: EvalConfig, paths: RunPaths) -> None:
        self.config = config
        self.paths = paths

    @property
    def source_root(self) -> Path:
        subdirectory = self.config.benchmark.source.subdirectory
        return self.paths.work_dir / subdirectory if subdirectory else self.paths.work_dir

    @property
    def training_allowed(self) -> bool:
        return True

    @abstractmethod
    def alignment_contract(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def doctor(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def run(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def normalize(self) -> list[TrajectoryDocument]:
        raise NotImplementedError
