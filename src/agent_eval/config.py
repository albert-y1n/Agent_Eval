from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class SourceSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["git", "local_copy"] = "git"
    url: str | None = None
    revision: str
    local_path: str | None = None
    subdirectory: str | None = None
    sparse_paths: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_location(self) -> SourceSpec:
        if self.kind == "git" and not self.url:
            raise ValueError("git source requires url")
        if self.kind == "local_copy" and not self.local_path:
            raise ValueError("local_copy source requires local_path")
        return self


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["deepseek"] = "deepseek"
    name: str = "deepseek-v4-flash"
    api_key_env: str = "DEEPSEEK_API_KEY"
    openai_base_url: str = "https://api.deepseek.com"
    anthropic_base_url: str = "https://api.deepseek.com/anthropic"
    reasoning_effort: Literal["max"] = "max"
    max_output_tokens: int = Field(default=65536, ge=1)
    request_timeout_seconds: int = Field(default=3600, ge=1)

    @model_validator(mode="after")
    def enforce_requested_model(self) -> ModelSpec:
        if self.name != "deepseek-v4-flash":
            raise ValueError("this suite is pinned to deepseek-v4-flash")
        if self.reasoning_effort != "max":
            raise ValueError("reasoning_effort must be max")
        return self


class HarnessSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    family: str
    implementation: str
    version: str | None = None
    max_turns: int | None = Field(default=None, ge=1)
    timeout_seconds: int = Field(default=3600, ge=1)
    bare: bool = True
    settings: dict[str, Any] = Field(default_factory=dict)


class BenchmarkSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    adapter: Literal[
        "automationbench",
        "workspace_bench",
        "workbuddy",
        "gdpval",
        "apex_agents",
    ]
    source: SourceSpec
    split: str
    task_ids: list[str] = Field(default_factory=list)
    limit: int | None = Field(default=None, ge=1)
    settings: dict[str, Any] = Field(default_factory=dict)


class ExecutionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    output_root: str = "runs"
    cache_root: str = ".cache"
    concurrency: int = Field(default=1, ge=1)
    retries: int = Field(default=1, ge=0)
    resume: bool = True
    prepare: bool = True
    normalize_trajectory: bool = True
    export_sft: bool = True
    audit: bool = True


class RunSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str | None = None
    mode: Literal["smoke", "full"]
    tags: list[str] = Field(default_factory=list)


class EvalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    run: RunSpec
    model: ModelSpec
    harness: HarnessSpec
    benchmark: BenchmarkSpec
    execution: ExecutionSpec = Field(default_factory=ExecutionSpec)

    def resolved_run_id(self) -> str:
        if self.run.id:
            return self.run.id
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        return f"{self.benchmark.adapter}-{self.run.mode}-{stamp}"

    def public_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def digest(self) -> str:
        raw = json.dumps(self.public_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda m: os.environ.get(m.group(1), m.group(0)), value)
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    return value


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(value, dict):
        raise TypeError(f"YAML root must be a mapping: {path}")
    return value


def load_config(path: str | Path) -> tuple[EvalConfig, Path]:
    config_path = Path(path).expanduser().resolve()
    raw = _load_yaml(config_path)
    model_raw = raw.get("model")
    if isinstance(model_raw, dict) and model_raw.get("preset"):
        preset_path = (config_path.parent / str(model_raw["preset"])).resolve()
        preset = _load_yaml(preset_path)
        raw["model"] = _deep_merge(preset, {k: v for k, v in model_raw.items() if k != "preset"})
    raw = _expand_env(raw)
    config = EvalConfig.model_validate(raw)
    return config, config_path
