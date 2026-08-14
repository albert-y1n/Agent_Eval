from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DatasetConfig:
    repo_id: str = "openai/gdpval"
    generation_revision: str = "a3848a2a812d5d4d0f08003fac3c8eac40805962"
    grading_revision: str = "11e7900cdcac61bc4daf59e65feb238acda98fbf"
    split: str = "train"


@dataclass(frozen=True)
class ModelConfig:
    provider: str = "deepseek"
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-v4-flash"
    api_key_env: str = "DEEPSEEK_API_KEY"
    reasoning_effort: str = "max"
    temperature: float = 1.0
    top_p: float = 0.95
    max_output_tokens: int = 65536
    request_timeout_seconds: float = 3600.0
    max_retries: int = 8


@dataclass(frozen=True)
class AgentConfig:
    profile: str = "paper_main"
    max_turns: int = 300
    task_timeout_seconds: int = 21600
    shell_timeout_seconds: int = 180
    max_tool_output_chars: int = 120000
    enable_web_search: bool = True
    enable_container_network: bool = True
    replicates: int = 3
    concurrency: int = 1


@dataclass(frozen=True)
class SandboxConfig:
    image: str = "gdpval-deepseek:paper-v1"
    dockerfile: str = "docker/Dockerfile"
    cpus: float = 4
    memory: str = "16g"
    pids_limit: int = 1024


@dataclass(frozen=True)
class GradingConfig:
    enabled: bool = True
    repeats: int = 3
    reasoning_effort: str = "max"
    enable_web_search: bool = False
    max_turns: int = 60
    task_timeout_seconds: int = 3600
    bootstrap_samples: int = 10000
    seed: int = 20250925


@dataclass(frozen=True)
class OutputConfig:
    root: str = "runs"
    save_raw_requests: bool = True
    save_raw_responses: bool = True
    save_full_tool_output: bool = True


@dataclass(frozen=True)
class Config:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    grading: GradingConfig = field(default_factory=GradingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def canonical_json(self) -> str:
        return json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))


def _section(cls: type[Any], raw: dict[str, Any], name: str) -> Any:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"config section {name!r} must be a mapping")
    allowed = set(cls.__dataclass_fields__)
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"unknown keys in {name}: {', '.join(unknown)}")
    return cls(**value)


def load_config(path: str | Path) -> Config:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("top-level config must be a mapping")
    allowed = {"dataset", "model", "agent", "sandbox", "grading", "output"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"unknown top-level config keys: {', '.join(unknown)}")
    config = Config(
        dataset=_section(DatasetConfig, raw, "dataset"),
        model=_section(ModelConfig, raw, "model"),
        agent=_section(AgentConfig, raw, "agent"),
        sandbox=_section(SandboxConfig, raw, "sandbox"),
        grading=_section(GradingConfig, raw, "grading"),
        output=_section(OutputConfig, raw, "output"),
    )
    validate_config(config)
    return config


def config_from_dict(raw: dict[str, Any]) -> Config:
    if not isinstance(raw, dict):
        raise ValueError("config must be a mapping")
    config = Config(
        dataset=_section(DatasetConfig, raw, "dataset"),
        model=_section(ModelConfig, raw, "model"),
        agent=_section(AgentConfig, raw, "agent"),
        sandbox=_section(SandboxConfig, raw, "sandbox"),
        grading=_section(GradingConfig, raw, "grading"),
        output=_section(OutputConfig, raw, "output"),
    )
    validate_config(config)
    return config


def validate_config(config: Config) -> None:
    if config.model.provider != "deepseek":
        raise ValueError("this reproduction intentionally permits only provider=deepseek")
    if config.model.model != "deepseek-v4-flash":
        raise ValueError("all LLM calls must use model=deepseek-v4-flash")
    if config.model.reasoning_effort != "max":
        raise ValueError("all generation LLM calls must use reasoning_effort=max")
    if config.model.temperature != 1.0 or config.model.top_p != 0.95:
        raise ValueError(
            "DeepSeek V4 Flash agent calls must use temperature=1.0 and top_p=0.95"
        )
    if config.grading.reasoning_effort != "max":
        raise ValueError("all judge LLM calls must use reasoning_effort=max")
    if config.agent.profile not in {"paper_main", "paper_elicited"}:
        raise ValueError("agent.profile must be paper_main or paper_elicited")
    for name, value in {
        "agent.max_turns": config.agent.max_turns,
        "agent.replicates": config.agent.replicates,
        "agent.concurrency": config.agent.concurrency,
        "grading.repeats": config.grading.repeats,
    }.items():
        if value < 1:
            raise ValueError(f"{name} must be >= 1")


def load_dotenv(path: str | Path = ".env") -> None:
    path = Path(path)
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def require_api_key(config: Config) -> str:
    value = os.environ.get(config.model.api_key_env, "").strip()
    if not value:
        raise RuntimeError(
            f"missing {config.model.api_key_env}; put it in GDPval/.env or export it"
        )
    return value
