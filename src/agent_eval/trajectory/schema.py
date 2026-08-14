from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class TrajectoryEvent(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    schema_version: Literal["agent-eval.trajectory-event.v1"] = Field(
        default="agent-eval.trajectory-event.v1",
        alias="schema",
        serialization_alias="schema",
    )
    seq: int = Field(ge=0)
    timestamp: str | None = None
    type: Literal[
        "system",
        "user",
        "assistant",
        "reasoning",
        "tool_call",
        "tool_result",
        "artifact",
        "score",
        "error",
        "metadata",
    ]
    role: str | None = None
    content: Any = None
    call_id: str | None = None
    tool_name: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    status: str | None = None
    exit_code: int | None = None


class TrajectoryDocument(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    schema_version: Literal["agent-eval.trajectory.v1"] = Field(
        default="agent-eval.trajectory.v1",
        alias="schema",
        serialization_alias="schema",
    )
    trajectory_id: str
    run_id: str
    benchmark: str
    task_id: str
    model: str
    harness_family: str
    harness_implementation: str
    reasoning_effort: Literal["max"] = "max"
    training_allowed: bool = True
    training_restriction: str | None = None
    status: str
    score: float | None = None
    events: list[TrajectoryEvent]
    raw_artifacts: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
