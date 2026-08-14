from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import httpx

from gdpval.agent import _truncate_for_model, _validate_grade, collect_deliverable_manifest
from gdpval.analysis import audit_trajectories, build_trajectory_index
from gdpval.config import Config, ModelConfig, config_from_dict, load_config, validate_config
from gdpval.dataset import Snapshot, _safe_relative, stage_files
from gdpval.deepseek import (
    DeepSeekResponsesClient,
    bash_tool,
    function_calls,
    output_text,
    parse_arguments,
    python_tool,
)
from gdpval.grading import _metrics, _position_candidate_as_a
from gdpval.prompts import PAPER_MAIN_SUFFIX, generation_prompt, judge_prompt
from gdpval.run import source_tree_hash
from gdpval.trajectory import TrajectoryWriter, read_trajectory


ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def test_paper_config_is_deepseek_only(self) -> None:
        config = load_config(ROOT / "config" / "paper_main.yaml")
        self.assertEqual(config.model.model, "deepseek-v4-flash")
        self.assertEqual(config.model.reasoning_effort, "max")
        self.assertEqual(config.model.temperature, 1.0)
        self.assertEqual(config.model.top_p, 0.95)
        self.assertEqual(config.grading.reasoning_effort, "max")
        self.assertFalse(config.grading.enable_web_search)
        self.assertEqual(config.agent.replicates, 3)
        self.assertEqual(config.agent.max_turns, 300)
        self.assertEqual(config.agent.task_timeout_seconds, 21600)
        self.assertEqual(config.dataset.generation_revision, "a3848a2a812d5d4d0f08003fac3c8eac40805962")
        self.assertEqual(
            config.dataset.grading_revision,
            "11e7900cdcac61bc4daf59e65feb238acda98fbf",
        )

    def test_other_model_rejected(self) -> None:
        config = Config(model=ModelConfig(model="not-deepseek"))
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_non_max_effort_rejected(self) -> None:
        config = Config(model=ModelConfig(reasoning_effort="high"))
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_round_trip_dict(self) -> None:
        config = load_config(ROOT / "config" / "smoke.yaml")
        self.assertEqual(config, config_from_dict(config.as_dict()))


class PromptTests(unittest.TestCase):
    def test_main_prompt_preserves_input_exactly(self) -> None:
        original = "task prompt  \n"
        self.assertEqual(generation_prompt(original, "paper_main"), original + PAPER_MAIN_SUFFIX)
        self.assertEqual(
            PAPER_MAIN_SUFFIX,
            """\nFiles can be found using the tools provided. Packages are installed in the environment, including:
libreoffice
aspose-words==25.8.0
av==11.0.0
cadquery==2.4.0
cadquery-ocp==7.7.0
pedalboard==0.9.9
pyloudnorm==0.1.1
srt==3.5.3
xlrd==2.0.1
Write your files in a new folder named `deliverable_files`. We will also grade your final message as part of the deliverable.""",
        )

    def test_judge_prompt_contains_public_rubric(self) -> None:
        prompt = judge_prompt("task", "PUBLIC RUBRIC", "[]", "A", "B")
        self.assertIn("PUBLIC RUBRIC", prompt)
        self.assertIn("Evaluate every rubric item", prompt)


class ResponseParsingTests(unittest.TestCase):
    def test_generation_tool_surface_matches_public_adapter(self) -> None:
        self.assertEqual(bash_tool()["name"], "bash")
        self.assertEqual(python_tool()["name"], "python")
        self.assertEqual(
            bash_tool()["parameters"]["properties"]["timeout_seconds"]["maximum"],
            180,
        )
        self.assertEqual(
            python_tool()["parameters"]["properties"]["timeout_seconds"]["maximum"],
            180,
        )

    def test_output_and_function_call_parsing(self) -> None:
        response = {
            "output": [
                {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "x"}]},
                {
                    "type": "function_call",
                    "call_id": "call-1",
                    "name": "shell",
                    "arguments": '{"command":"ls"}',
                },
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "done"}],
                },
            ]
        }
        self.assertEqual(output_text(response), "done")
        calls = function_calls(response)
        self.assertEqual(len(calls), 1)
        self.assertEqual(parse_arguments(calls[0]), {"command": "ls"})

    def test_request_logging_never_contains_authorization(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            task_dir = Path(temp)
            trajectory = TrajectoryWriter(task_dir)

            def handler(request: httpx.Request) -> httpx.Response:
                self.assertEqual(request.headers["authorization"], "Bearer TOP-SECRET")
                return httpx.Response(
                    200,
                    json={
                        "id": "resp-1",
                        "status": "completed",
                        "model": "deepseek-v4-flash-0731",
                        "output": [
                            {
                                "type": "message",
                                "content": [{"type": "output_text", "text": "ok"}],
                            }
                        ],
                        "usage": {"input_tokens": 1, "output_tokens": 1},
                    },
                )

            client = DeepSeekResponsesClient(ModelConfig(max_retries=1), "TOP-SECRET")
            client.client.close()
            client.client = httpx.Client(
                transport=httpx.MockTransport(handler),
                headers={"Authorization": "Bearer TOP-SECRET", "Content-Type": "application/json"},
            )
            try:
                client.create_response(
                    input_items=[{"role": "user", "content": "hi"}],
                    instructions=None,
                    tools=[],
                    reasoning_effort="max",
                    user="test",
                    trajectory=trajectory,
                    turn=1,
                )
            finally:
                client.close()
            for path in task_dir.rglob("*"):
                if path.is_file():
                    self.assertNotIn("TOP-SECRET", path.read_text(encoding="utf-8"))


class DatasetTests(unittest.TestCase):
    def test_safe_path_rejects_traversal(self) -> None:
        with self.assertRaises(ValueError):
            _safe_relative("reference_files/../secret", "reference_files")

    def test_stage_files_flattens_hash_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "snapshot" / "reference_files" / "hash" / "file.txt"
            source.parent.mkdir(parents=True)
            source.write_text("hello", encoding="utf-8")
            snapshot = Snapshot("generation", "x/y", "rev", "sha", root / "snapshot")
            destination = root / "staged"
            manifest = stage_files(
                snapshot,
                ["reference_files/hash/file.txt"],
                destination,
                prefix="reference_files",
                flatten_hash_directory=True,
            )
            self.assertEqual((destination / "file.txt").read_text(), "hello")
            self.assertEqual(manifest[0]["staged_path"], "file.txt")


class TrajectoryTests(unittest.TestCase):
    def test_append_index_and_audit(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "run"
            task_dir = run / "replicate_001" / "tasks" / "task-1" / "attempt_001"
            writer = TrajectoryWriter(task_dir)
            artifact = writer.save_text_artifact("one.txt", "full output")
            writer.append("task_start")
            writer.append("tool_end", stdout_artifact=artifact)
            self.assertEqual([event["sequence"] for event in read_trajectory(writer.path)], [1, 2])
            index = build_trajectory_index(run)
            row = json.loads(index.read_text(encoding="utf-8").strip())
            self.assertEqual(row["task_id"], "task-1")
            self.assertTrue(audit_trajectories(run)["ok"])

    def test_deliverable_manifest_rejects_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "real.txt").write_text("x", encoding="utf-8")
            (root / "link.txt").symlink_to(root / "real.txt")
            with self.assertRaises(ValueError):
                collect_deliverable_manifest(root)

    def test_source_tree_hash_ignores_python_cache_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "src" / "pkg" / "__pycache__").mkdir(parents=True)
            (root / "src" / "pkg" / "module.py").write_text("VALUE = 1\n")
            cache = root / "src" / "pkg" / "__pycache__" / "module.cpython-311.pyc"
            cache.write_bytes(b"first")
            (root / "pyproject.toml").write_text("[project]\nname='test'\n")
            before = source_tree_hash(root)
            cache.write_bytes(b"second")
            self.assertEqual(before, source_tree_hash(root))

class MetricsTests(unittest.TestCase):
    def test_grade_totals_are_derived_from_complete_public_rubric(self) -> None:
        rubric = [
            {"rubric_item_id": "positive", "score": 2, "criterion": "good"},
            {"rubric_item_id": "penalty", "score": -5, "criterion": "bad"},
        ]
        grade = _validate_grade(
            {
                "winner": "B",
                "total_a": -3,
                "total_b": 2,
                "confidence": 90,
                "rationale": "B has the higher rubric total.",
                "rubric_results": [
                    {
                        "rubric_item_id": "positive",
                        "criterion": "good",
                        "score_value": 2,
                        "a_satisfied": True,
                        "b_satisfied": True,
                        "a_points": 2,
                        "b_points": 2,
                        "a_evidence": "present",
                        "b_evidence": "present",
                    },
                    {
                        "rubric_item_id": "penalty",
                        "criterion": "bad",
                        "score_value": -5,
                        "a_satisfied": True,
                        "b_satisfied": False,
                        "a_points": -5,
                        "b_points": 0,
                        "a_evidence": "bad condition present",
                        "b_evidence": "bad condition absent",
                    },
                ],
            },
            rubric,
        )
        self.assertEqual(grade["total_a"], -3)
        self.assertEqual(grade["total_b"], 2)

    def test_grade_rejects_rewritten_public_criterion(self) -> None:
        rubric = [{"rubric_item_id": "one", "score": 1, "criterion": "exact text"}]
        with self.assertRaisesRegex(ValueError, "criterion mismatch"):
            _validate_grade(
                {
                    "winner": "A",
                    "total_a": 1,
                    "total_b": 0,
                    "confidence": 80,
                    "rationale": "A satisfies it.",
                    "rubric_results": [
                        {
                            "rubric_item_id": "one",
                            "criterion": "rewritten text",
                            "score_value": 1,
                            "a_satisfied": True,
                            "b_satisfied": False,
                            "a_points": 1,
                            "b_points": 0,
                            "a_evidence": "present",
                            "b_evidence": "absent",
                        }
                    ],
                },
                rubric,
            )

    def test_metrics(self) -> None:
        rows = [
            {"task_id": "1", "candidate_verdict": "win"},
            {"task_id": "1", "candidate_verdict": "tie"},
            {"task_id": "2", "candidate_verdict": "loss"},
        ]
        config = Config()
        value = _metrics(rows, config)
        self.assertAlmostEqual(value["win_rate"], 1 / 3)
        self.assertAlmostEqual(value["win_plus_tie_rate"], 2 / 3)
        self.assertAlmostEqual(value["preference_score"], 0.5)

    def test_position_alternates(self) -> None:
        first = _position_candidate_as_a(7, "task", 1, 1)
        second = _position_candidate_as_a(7, "task", 1, 2)
        third = _position_candidate_as_a(7, "task", 1, 3)
        self.assertNotEqual(first, second)
        self.assertEqual(first, third)

    def test_tool_context_truncation(self) -> None:
        value, truncated = _truncate_for_model("0123456789", 6)
        self.assertTrue(truncated)
        self.assertIn("omitted", value)

if __name__ == "__main__":
    unittest.main()
