from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent_eval.config import load_config
from agent_eval.paths import RunPaths

ROOT = Path(__file__).resolve().parents[1]


def test_automation_smoke_config_is_pinned() -> None:
    config, _ = load_config(ROOT / "configs/smoke/automationbench.yaml")
    assert config.model.name == "deepseek-v4-flash"
    assert config.model.reasoning_effort == "max"
    assert config.benchmark.split == "public"
    assert config.benchmark.settings["toolset"] == "api"
    assert config.benchmark.settings["max_steps"] == 50
    assert config.benchmark.settings["uv_index"].startswith("https://")
    assert config.run.id == "smoke-automationbench-locked-deepseek-v4-flash-max"


def test_reasoning_effort_cannot_be_lowered(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    source = (ROOT / "configs/smoke/automationbench.yaml").read_text()
    source = source.replace("reasoning_effort: max", "reasoning_effort: high")
    source = source.replace("preset: ../models/deepseek-v4-flash.yaml", "")
    path.write_text(source)
    with pytest.raises(ValidationError):
        load_config(path)


@pytest.mark.parametrize(
    "relative",
    [
        str(path.relative_to(ROOT))
        for directory in (ROOT / "configs/smoke", ROOT / "configs/runs")
        for path in sorted(directory.glob("*.yaml"))
    ],
)
def test_every_run_is_pinned_to_requested_model_and_effort(relative: str) -> None:
    config, _ = load_config(ROOT / relative)
    assert config.model.name == "deepseek-v4-flash"
    assert config.model.reasoning_effort == "max"


def test_apex_disables_sft_export() -> None:
    config, _ = load_config(ROOT / "configs/runs/apex-agents-full-480.yaml")
    assert config.execution.export_sft is False
    assert config.benchmark.settings["dataset_revision"] == (
        "92c86856cf1b11f9833a8a076b3a45a63afa3929"
    )
    assert config.benchmark.settings["hf_endpoint"] == "https://hf-mirror.com"
    assert config.benchmark.settings["retain_snapshots_after_grading"] is False


def test_runs_directory_has_one_complete_yaml_per_benchmark() -> None:
    paths = sorted((ROOT / "configs/runs").glob("*.yaml"))
    configs = [load_config(path)[0] for path in paths]
    assert len(paths) == 5
    assert {config.benchmark.adapter for config in configs} == {
        "automationbench",
        "workspace_bench",
        "workbuddy",
        "gdpval",
        "apex_agents",
    }
    assert all(config.run.mode == "full" for config in configs)
    assert all(config.benchmark.limit is None for config in configs)


def test_full_workspace_workbuddy_and_gdpval_protocols() -> None:
    workspace, _ = load_config(ROOT / "configs/runs/workspace-bench-lite-100.yaml")
    assert workspace.benchmark.split == "lite"
    assert workspace.execution.concurrency == 4

    workbuddy, _ = load_config(ROOT / "configs/runs/workbuddy-code-80.yaml")
    assert workbuddy.benchmark.settings["subset"] == "code"
    assert workbuddy.benchmark.settings["n_attempts"] == 3

    gdpval, _ = load_config(ROOT / "configs/runs/gdpval-public-220.yaml")
    assert gdpval.harness.max_turns == 300
    assert gdpval.benchmark.settings["replicates"] == 3
    assert gdpval.benchmark.settings["judge_repeats"] == 3
    assert gdpval.benchmark.settings["bootstrap_samples"] == 10000


def test_full_workbuddy_selects_all_tasks(tmp_path: Path) -> None:
    from agent_eval.adapters.workbuddy import WorkBuddyAdapter

    config, config_path = load_config(ROOT / "configs/runs/workbuddy-code-80.yaml")
    paths = replace(
        RunPaths.from_config(config, config_path),
        work_dir=tmp_path / "workspace",
        raw_dir=tmp_path / "raw",
    )
    paths.raw_dir.mkdir(parents=True)
    task_root = paths.work_dir / "datasets/wb-bench-code-v1.0/tasks"
    for task_id in ("task-c", "task-a", "task-b"):
        (task_root / task_id).mkdir(parents=True)
    adapter = WorkBuddyAdapter(config, paths)
    assert [path.name for path in adapter._selected_task_dirs()] == [
        "task-a",
        "task-b",
        "task-c",
    ]


def test_root_scripts_are_reduced_to_run_sh() -> None:
    scripts = sorted(path.name for path in (ROOT / "scripts").iterdir() if path.is_file())
    assert scripts == ["run.sh"]
    assert (ROOT / "scripts/run.sh").stat().st_mode & 0o111


def test_gdpval_uses_vendored_source_and_ignored_cache() -> None:
    config, config_path = load_config(ROOT / "configs/smoke/gdpval.yaml")
    source = (config_path.parent / str(config.benchmark.source.local_path)).resolve()
    assert source == ROOT / "vendor/gdpval"
    assert (source / "LICENSE").is_file()
    assert (source / "NOTICE").is_file()
    assert (source / "src/gdpval/grading.py").is_file()
    assert config.benchmark.settings["dataset_cache"] == ".cache/gdpval-data"


def test_apex_grading_compatibility_is_narrowly_declared() -> None:
    source = (ROOT / "src/agent_eval/adapters/apex_agents.py").read_text()
    assert 'not model.startswith("deepseek/")' in source
    assert '"omitted_parameter": "response_format"' in source
    harness = (ROOT / "src/agent_eval/harnesses/apex_claude.py").read_text()
    assert '"IS_SANDBOX": "1"' in harness


def test_apex_deny_local_tools_covers_claude_orchestration() -> None:
    from agent_eval.claude_code import MCP_ONLY_DENIED_TOOLS, claude_settings

    denied = set(claude_settings(deny_local_tools=True)["permissions"]["deny"])
    assert {
        "Bash",
        "Edit",
        "Read",
        "Task",
        "Skill",
        "Workflow",
        "WebFetch",
        "WebSearch",
        "Write",
    } <= denied
    assert denied >= set(MCP_ONLY_DENIED_TOOLS)
