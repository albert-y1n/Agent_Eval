import json

from agent_eval.adapters.automationbench import AutomationBenchAdapter, _tool_call
from agent_eval.config import load_config
from agent_eval.paths import RunPaths


def test_tool_call_normalizes_automationbench_string_export() -> None:
    exported = '{"id":"call_1","name":"api_fetch","arguments":"{\\"url\\":\\"x\\"}"}'

    assert _tool_call(exported) == ("call_1", "api_fetch", '{"url":"x"}')


def test_tool_call_normalizes_openai_shape() -> None:
    exported = {
        "id": "call_2",
        "function": {"name": "api_search", "arguments": '{"query":"x"}'},
    }

    assert _tool_call(exported) == ("call_2", "api_search", '{"query":"x"}')


def test_normalizer_marks_unexecuted_native_tool_calls(tmp_path) -> None:
    config, config_path = load_config("configs/smoke/automationbench.yaml")
    config.execution.output_root = str(tmp_path / "runs")
    paths = RunPaths.from_config(config, config_path)
    paths.ensure()
    payload = {
        "tasks": [
            {
                "id": 1,
                "name": "sales.example",
                "score": 0.0,
                "passed": False,
                "messages": [
                    {"role": "user", "content": "do it"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {"name": "api_fetch", "arguments": "{}"},
                            }
                        ],
                    },
                ],
            }
        ]
    }
    adapter = AutomationBenchAdapter(config, paths)
    adapter.export_path.write_text(json.dumps(payload))
    document = adapter.normalize()[0]
    synthetic = [event for event in document.events if event.status == "not_executed"]
    assert len(synthetic) == 1
    assert synthetic[0].call_id == "call_1"
    assert document.metadata["synthetic_not_executed_tool_results"] == ["call_1"]
