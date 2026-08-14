from agent_eval.trajectory.audit import audit_trajectory
from agent_eval.trajectory.schema import TrajectoryDocument, TrajectoryEvent
from agent_eval.trajectory.sft import to_sft_row, write_sft


def sample_document() -> TrajectoryDocument:
    return TrajectoryDocument(
        trajectory_id="run:task",
        run_id="run",
        benchmark="example",
        task_id="task",
        model="deepseek-v4-flash",
        harness_family="claude_code",
        harness_implementation="example",
        status="passed",
        score=1.0,
        events=[
            TrajectoryEvent(seq=0, type="user", role="user", content="do it"),
            TrajectoryEvent(
                seq=1,
                type="reasoning",
                role="assistant",
                content="plan",
                reasoning_effort="max",
            ),
            TrajectoryEvent(
                seq=2,
                type="tool_call",
                role="assistant",
                call_id="c1",
                tool_name="shell",
                content='{"command":"true"}',
            ),
            TrajectoryEvent(
                seq=3,
                type="tool_result",
                role="tool",
                call_id="c1",
                tool_name="shell",
                content="",
            ),
            TrajectoryEvent(
                seq=4,
                type="assistant",
                role="assistant",
                content="done",
                reasoning_effort="max",
            ),
        ],
    )


def test_sft_keeps_reasoning_and_tools() -> None:
    row = to_sft_row(sample_document())
    assert row["metadata"]["reasoning_effort"] == "max"
    assert any(message.get("tool_calls") for message in row["messages"])
    assert any(message.get("reasoning_content") == "plan" for message in row["messages"])


def test_sft_serializes_structured_tool_payloads() -> None:
    document = sample_document()
    document.events[2].content = {"command": "true"}
    document.events[3].content = {"ok": True}
    row = to_sft_row(document)
    call = next(message for message in row["messages"] if message.get("tool_calls"))
    result = next(message for message in row["messages"] if message["role"] == "tool")
    assert call["tool_calls"][0]["function"]["arguments"] == '{"command":"true"}'
    assert result["content"] == '{"ok":true}'


def test_reasoning_before_tool_call_attaches_to_tool_call_message() -> None:
    row = to_sft_row(sample_document())
    tool_message = next(message for message in row["messages"] if message.get("tool_calls"))
    assert tool_message["reasoning_content"] == "plan"


def test_trajectory_audit() -> None:
    report = audit_trajectory(sample_document())
    assert report["ok"]
    assert report["tool_call_count"] == 1
    assert report["tool_result_count"] == 1


def test_trajectory_audit_rejects_unpaired_tools_and_missing_effort() -> None:
    document = sample_document()
    document.events[1].reasoning_effort = None
    document.events.pop(3)
    for seq, event in enumerate(document.events):
        event.seq = seq
    report = audit_trajectory(document)
    assert not report["ok"]
    assert "assistant/reasoning events are missing reasoning_effort" in report["errors"]
    assert any("without recorded result" in error for error in report["errors"])


def test_trajectory_audit_rejects_missing_raw_artifacts(tmp_path) -> None:
    document = sample_document()
    document.raw_artifacts = [str(tmp_path / "missing.json")]
    report = audit_trajectory(document)
    assert not report["ok"]
    assert any("raw artifacts do not exist" in error for error in report["errors"])


def test_training_restricted_trajectory_cannot_be_exported(tmp_path) -> None:
    document = sample_document().model_copy(
        update={
            "training_allowed": False,
            "training_restriction": "evaluation only",
        }
    )
    import pytest

    with pytest.raises(ValueError):
        write_sft(document, tmp_path)
