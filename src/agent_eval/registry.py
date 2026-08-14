from __future__ import annotations

from .adapters.base import BenchmarkAdapter
from .config import EvalConfig
from .paths import RunPaths


def create_adapter(config: EvalConfig, paths: RunPaths) -> BenchmarkAdapter:
    if config.benchmark.adapter == "automationbench":
        from .adapters.automationbench import AutomationBenchAdapter

        return AutomationBenchAdapter(config, paths)
    if config.benchmark.adapter == "workspace_bench":
        from .adapters.workspace_bench import WorkspaceBenchAdapter

        return WorkspaceBenchAdapter(config, paths)
    if config.benchmark.adapter == "workbuddy":
        from .adapters.workbuddy import WorkBuddyAdapter

        return WorkBuddyAdapter(config, paths)
    if config.benchmark.adapter == "gdpval":
        from .adapters.gdpval import GDPvalAdapter

        return GDPvalAdapter(config, paths)
    if config.benchmark.adapter == "apex_agents":
        from .adapters.apex_agents import ApexAgentsAdapter

        return ApexAgentsAdapter(config, paths)
    raise ValueError(f"unknown adapter: {config.benchmark.adapter}")
