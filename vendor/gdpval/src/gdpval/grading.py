from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import json
import random
import threading
from pathlib import Path
from typing import Any, Iterable

from .agent import run_judge_agent
from .config import Config, require_api_key
from .dataset import (
    Snapshot,
    TaskRecord,
    join_generation_and_grading,
    load_active_snapshots,
    stage_files,
    task_records,
    validate_generation_dataset,
)
from .deepseek import DeepSeekResponsesClient
from .prompts import judge_prompt
from .run import latest_successful_attempt, run_lock
from .sandbox import DockerSandbox, image_exists
from .trajectory import TrajectoryWriter, atomic_write_json, utc_now


def _position_candidate_as_a(seed: int, task_id: str, replicate: int, repeat: int) -> bool:
    key = f"{seed}:{task_id}:{replicate}".encode("utf-8")
    initial = hashlib.sha256(key).digest()[0] & 1
    return bool((initial + repeat - 1) % 2 == 0)


def _next_attempt(root: Path) -> tuple[int, Path]:
    values: list[int] = []
    for path in root.glob("attempt_*"):
        try:
            values.append(int(path.name.split("_", 1)[1]))
        except (IndexError, ValueError):
            pass
    number = max(values, default=0) + 1
    return number, root / f"attempt_{number:03d}"


def _completed_grade(root: Path) -> Path | None:
    status_path = root / "status.json"
    if not status_path.exists():
        return None
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("status") != "completed":
        return None
    attempt_name = status.get("active_attempt")
    if not isinstance(attempt_name, str):
        return None
    path = root / attempt_name
    return path if path.is_dir() else None


def _write_status(root: Path, attempt: Path, status: dict[str, Any]) -> None:
    atomic_write_json(attempt / "status.json", status)
    atomic_write_json(root / "status.json", {**status, "active_attempt": attempt.name})


def _copy_candidate_text(attempt: Path) -> str:
    path = attempt / "final.txt"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def grade_one(
    *,
    generation_task: TaskRecord,
    gold_task: TaskRecord,
    generation_snapshot: Snapshot,
    grading_snapshot: Snapshot,
    candidate_attempt: Path,
    run_dir: Path,
    replicate: int,
    repeat: int,
    config: Config,
    api_key: str,
    force: bool,
) -> dict[str, Any]:
    grade_root = (
        run_dir
        / "grading"
        / config.model.model
        / f"replicate_{replicate:03d}"
        / generation_task.task_id
        / f"repeat_{repeat:03d}"
    )
    existing = _completed_grade(grade_root)
    if existing is not None and not force:
        return {
            "status": "skipped_completed",
            "task_id": generation_task.task_id,
            "replicate": replicate,
            "repeat": repeat,
            "attempt_dir": str(existing),
        }

    attempt_number, attempt_dir = _next_attempt(grade_root)
    attempt_dir.mkdir(parents=True, exist_ok=False)
    trajectory = TrajectoryWriter(attempt_dir)
    reference_dir = attempt_dir / "reference_files"
    human_dir = attempt_dir / "human_deliverable"
    reference_manifest = stage_files(
        generation_snapshot,
        generation_task.reference_files,
        reference_dir,
        prefix="reference_files",
        flatten_hash_directory=True,
    )
    human_manifest = stage_files(
        grading_snapshot,
        gold_task.deliverable_files,
        human_dir,
        prefix="deliverable_files",
        flatten_hash_directory=True,
    )
    candidate_dir = candidate_attempt / "deliverable_files"
    if not candidate_dir.is_dir():
        candidate_dir.mkdir(parents=True)
    candidate_text = _copy_candidate_text(candidate_attempt)
    public_human_gold_available = bool(gold_task.deliverable_files)
    candidate_as_a = not public_human_gold_available or _position_candidate_as_a(
        config.grading.seed, generation_task.task_id, replicate, repeat
    )
    if candidate_as_a:
        a_dir, b_dir = candidate_dir, human_dir
        a_text, b_text = candidate_text, ""
        assignment = {
            "A": "candidate",
            "B": "human" if public_human_gold_available else "unavailable_public_human_gold",
        }
    else:
        a_dir, b_dir = human_dir, candidate_dir
        a_text, b_text = "", candidate_text
        assignment = {"A": "human", "B": "candidate"}

    prompt = judge_prompt(
        generation_task.prompt,
        gold_task.rubric_pretty,
        gold_task.rubric_json,
        a_text,
        b_text,
        public_human_gold_available,
    )
    rubric_items = json.loads(gold_task.rubric_json)
    if not isinstance(rubric_items, list):
        raise ValueError(f"rubric_json is not a list for task {generation_task.task_id}")
    metadata = {
        "task_id": generation_task.task_id,
        "sector": generation_task.sector,
        "occupation": generation_task.occupation,
        "replicate": replicate,
        "repeat": repeat,
        "attempt": attempt_number,
        "candidate_attempt": str(candidate_attempt.relative_to(run_dir)),
        "assignment": assignment,
        "reference_manifest": reference_manifest,
        "human_manifest": human_manifest,
        "public_human_gold_available": public_human_gold_available,
        "comparison_mode": (
            "candidate_vs_public_human_gold"
            if public_human_gold_available
            else "candidate_absolute_rubric_only"
        ),
        "rubric_pretty": gold_task.rubric_pretty,
        "rubric_json": gold_task.rubric_json,
    }
    atomic_write_json(attempt_dir / "judge_task.json", metadata)
    trajectory.append("judge_start", **metadata, prompt=prompt)
    _write_status(
        grade_root,
        attempt_dir,
        {
            "status": "running",
            "task_id": generation_task.task_id,
            "replicate": replicate,
            "repeat": repeat,
            "attempt": attempt_number,
            "started_at": utc_now(),
        },
    )
    mounts = {
        reference_dir: ("/workspace/reference_files", True),
        a_dir: ("/workspace/deliverable_A", True),
        b_dir: ("/workspace/deliverable_B", True),
    }
    try:
        with DeepSeekResponsesClient(config.model, api_key) as client:
            with DockerSandbox(
                config,
                mounts,
                trajectory,
                purpose=f"judge-r{replicate:03d}-g{repeat:03d}",
            ) as sandbox:
                result = run_judge_agent(
                    prompt=prompt,
                    user_id=(
                        f"gdpval-judge-{generation_task.task_id}-"
                        f"r{replicate:03d}-g{repeat:03d}"
                    ),
                    client=client,
                    sandbox=sandbox,
                    trajectory=trajectory,
                    config=config,
                    rubric_items=rubric_items,
                )
        winner = result.grade["winner"]
        candidate_verdict: str | None = None
        if public_human_gold_available:
            if winner == "tie":
                candidate_verdict = "tie"
            elif assignment[winner] == "candidate":
                candidate_verdict = "win"
            else:
                candidate_verdict = "loss"
        candidate_side = "a" if assignment["A"] == "candidate" else "b"
        human_side = "b" if candidate_side == "a" else "a"
        positive_available = sum(
            max(float(item.get("score_value", 0)), 0.0)
            for item in result.grade["rubric_results"]
        )
        candidate_total = float(result.grade[f"total_{candidate_side}"])
        human_total = (
            float(result.grade[f"total_{human_side}"])
            if public_human_gold_available
            else None
        )
        grade_result = {
            "task_id": generation_task.task_id,
            "sector": generation_task.sector,
            "occupation": generation_task.occupation,
            "replicate": replicate,
            "repeat": repeat,
            "assignment": assignment,
            "comparison_mode": (
                "candidate_vs_public_human_gold"
                if public_human_gold_available
                else "candidate_absolute_rubric_only"
            ),
            "public_human_gold_available": public_human_gold_available,
            "candidate_verdict": candidate_verdict,
            "candidate_rubric_total": candidate_total,
            "human_rubric_total": human_total,
            "positive_rubric_points_available": positive_available,
            "candidate_normalized_net_score": (
                candidate_total / positive_available if positive_available else None
            ),
            "human_normalized_net_score": (
                human_total / positive_available
                if human_total is not None and positive_available
                else None
            ),
            "raw_grade": result.grade,
            "turns": result.turns,
            "usage": result.usage,
            "model_versions": list(result.model_versions),
            "completed_at": result.completed_at,
        }
        atomic_write_json(attempt_dir / "grade_result.json", grade_result)
        status = {
            "status": "completed",
            **grade_result,
            "attempt": attempt_number,
        }
        _write_status(grade_root, attempt_dir, status)
        return {**status, "attempt_dir": str(attempt_dir)}
    except BaseException as exc:
        trajectory.append("judge_error", error_type=type(exc).__name__, error=str(exc))
        status = {
            "status": "failed",
            "task_id": generation_task.task_id,
            "replicate": replicate,
            "repeat": repeat,
            "attempt": attempt_number,
            "failed_at": utc_now(),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        _write_status(grade_root, attempt_dir, status)
        return {**status, "attempt_dir": str(attempt_dir)}


def grade_run(
    *,
    run_dir: Path,
    project_root: Path,
    config: Config,
    force: bool = False,
) -> Path:
    if not image_exists(config.sandbox.image):
        raise RuntimeError(
            f"Docker image {config.sandbox.image!r} is missing; run `gdpval build-image`"
        )
    api_key = require_api_key(config)
    snapshots = load_active_snapshots(project_root)
    generation = task_records(snapshots["generation"], config.dataset.split)
    grading = task_records(snapshots["grading"], config.dataset.split)
    validate_generation_dataset(generation)
    pairs = join_generation_and_grading(generation, grading)
    selected_ids = set(
        json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))["selection"][
            "task_ids"
        ]
    )
    jobs: list[tuple[int, int, TaskRecord, TaskRecord, Path]] = []
    for replicate in range(1, config.agent.replicates + 1):
        for generation_task, gold_task in pairs:
            if generation_task.task_id not in selected_ids:
                continue
            task_root = (
                run_dir
                / f"replicate_{replicate:03d}"
                / "tasks"
                / generation_task.task_id
            )
            candidate = latest_successful_attempt(task_root)
            if candidate is None:
                continue
            for repeat in range(1, config.grading.repeats + 1):
                jobs.append((replicate, repeat, generation_task, gold_task, candidate))

    grading_root = run_dir / "grading" / config.model.model
    grading_root.mkdir(parents=True, exist_ok=True)
    lock_dir = grading_root / "_lock"
    results: list[dict[str, Any]] = []
    results_lock = threading.Lock()
    manifest_path = grading_root / "grading_manifest.json"
    manifest = {
        "created_at": utc_now(),
        "status": "running",
        "run_id": run_dir.name,
        "judge_model": config.model.model,
        "repeats": config.grading.repeats,
        "jobs": len(jobs),
        "selected_tasks_with_public_human_gold": len(
            {
                generation_task.task_id
                for _, _, generation_task, gold_task, _ in jobs
                if gold_task.deliverable_files
            }
        ),
        "selected_tasks_without_public_human_gold": len(
            {
                generation_task.task_id
                for _, _, generation_task, gold_task, _ in jobs
                if not gold_task.deliverable_files
            }
        ),
        "standard_metric_note": (
            "The original GDPval headline protocol compares each model deliverable against the "
            "task-writer human deliverable using blinded occupation-matched experts. The paper "
            "does not specify exact public-rubric point summation as the human decision rule. "
            "As requested, this local proxy evaluates every v2 public-rubric item for both sides, "
            "sums its published point values, and derives the pairwise winner only from those "
            "totals. The DeepSeek judge remains a proxy for the original human/automated graders."
        ),
    }

    with run_lock(lock_dir):
        atomic_write_json(manifest_path, manifest)

        def execute(job: tuple[int, int, TaskRecord, TaskRecord, Path]) -> dict[str, Any]:
            replicate, repeat, generation_task, gold_task, candidate = job
            result = grade_one(
                generation_task=generation_task,
                gold_task=gold_task,
                generation_snapshot=snapshots["generation"],
                grading_snapshot=snapshots["grading"],
                candidate_attempt=candidate,
                run_dir=run_dir,
                replicate=replicate,
                repeat=repeat,
                config=config,
                api_key=api_key,
                force=force,
            )
            with results_lock:
                results.append(result)
                counts: dict[str, int] = {}
                for row in results:
                    status = str(row.get("status", "unknown"))
                    counts[status] = counts.get(status, 0) + 1
                atomic_write_json(
                    manifest_path,
                    {**manifest, "updated_at": utc_now(), "counts": counts},
                )
            print(
                f"[{len(results)}/{len(jobs)}] judge r{replicate:03d} g{repeat:03d} "
                f"{generation_task.task_id} {result['status']}",
                flush=True,
            )
            return result

        if config.agent.concurrency == 1:
            for job in jobs:
                execute(job)
        else:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=config.agent.concurrency
            ) as executor:
                list(executor.map(execute, jobs))

        counts: dict[str, int] = {}
        for row in results:
            status = str(row.get("status", "unknown"))
            counts[status] = counts.get(status, 0) + 1
        atomic_write_json(
            manifest_path,
            {
                **manifest,
                "updated_at": utc_now(),
                "completed_at": utc_now(),
                "status": "completed" if counts.get("failed", 0) == 0 else "completed_with_errors",
                "counts": counts,
            },
        )
    write_grade_report(run_dir=run_dir, config=config)
    return grading_root


def iter_completed_grades(run_dir: Path, config: Config) -> Iterable[dict[str, Any]]:
    root = run_dir / "grading" / config.model.model
    if not root.exists():
        return
    for status_path in sorted(root.glob("replicate_*/**/repeat_*/status.json")):
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("status") != "completed":
            continue
        attempt_name = status.get("active_attempt")
        if not isinstance(attempt_name, str):
            continue
        result_path = status_path.parent / attempt_name / "grade_result.json"
        if result_path.exists():
            yield json.loads(result_path.read_text(encoding="utf-8"))


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def _percentile(sorted_values: list[float], probability: float) -> float:
    if not sorted_values:
        return float("nan")
    position = probability * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def _bootstrap_task_ci(
    rows: list[dict[str, Any]],
    value_key: str,
    samples: int,
    seed: int,
) -> list[float]:
    by_task: dict[str, list[float]] = {}
    for row in rows:
        by_task.setdefault(row["task_id"], []).append(float(row[value_key]))
    task_values = [_mean(values) for values in by_task.values()]
    if not task_values:
        return [float("nan"), float("nan")]
    rng = random.Random(seed)
    estimates = sorted(
        _mean([rng.choice(task_values) for _ in task_values]) for _ in range(samples)
    )
    return [_percentile(estimates, 0.025), _percentile(estimates, 0.975)]


def _metrics(rows: list[dict[str, Any]], config: Config) -> dict[str, Any]:
    if not rows:
        return {
            "judgments": 0,
            "tasks": 0,
            "wins": 0,
            "ties": 0,
            "losses": 0,
            "win_rate": None,
            "win_plus_tie_rate": None,
            "preference_score": None,
        }
    verdicts = [row["candidate_verdict"] for row in rows]
    wins = verdicts.count("win")
    ties = verdicts.count("tie")
    losses = verdicts.count("loss")
    for row in rows:
        verdict = row["candidate_verdict"]
        row["win_value"] = 1.0 if verdict == "win" else 0.0
        row["win_plus_tie_value"] = 0.0 if verdict == "loss" else 1.0
        row["preference_value"] = 1.0 if verdict == "win" else 0.5 if verdict == "tie" else 0.0
    return {
        "judgments": len(rows),
        "tasks": len({row["task_id"] for row in rows}),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_rate": wins / len(rows),
        "win_rate_95_ci_task_bootstrap": _bootstrap_task_ci(
            rows, "win_value", config.grading.bootstrap_samples, config.grading.seed
        ),
        "win_plus_tie_rate": (wins + ties) / len(rows),
        "win_plus_tie_rate_95_ci_task_bootstrap": _bootstrap_task_ci(
            rows,
            "win_plus_tie_value",
            config.grading.bootstrap_samples,
            config.grading.seed + 1,
        ),
        "preference_score": (wins + 0.5 * ties) / len(rows),
        "preference_score_95_ci_task_bootstrap": _bootstrap_task_ci(
            rows,
            "preference_value",
            config.grading.bootstrap_samples,
            config.grading.seed + 2,
        ),
    }


def write_grade_report(*, run_dir: Path, config: Config) -> Path:
    rows = list(iter_completed_grades(run_dir, config))
    run_manifest_path = run_dir / "run_manifest.json"
    run_manifest = (
        json.loads(run_manifest_path.read_text(encoding="utf-8"))
        if run_manifest_path.is_file()
        else {}
    )
    report_dir = run_dir / "reports"
    report_dir.mkdir(exist_ok=True)
    jsonl_path = report_dir / "deepseek_judgments.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    pairwise_rows = [
        row for row in rows if row.get("candidate_verdict") in {"win", "tie", "loss"}
    ]
    overall = _metrics(pairwise_rows, config)
    absolute_rows = [
        row for row in rows if isinstance(row.get("candidate_normalized_net_score"), (int, float))
    ]
    absolute_rubric = {
        "judgments": len(absolute_rows),
        "tasks": len({row["task_id"] for row in absolute_rows}),
        "mean_candidate_normalized_net_score": _mean(
            [float(row["candidate_normalized_net_score"]) for row in absolute_rows]
        )
        if absolute_rows
        else None,
        "mean_candidate_normalized_net_score_95_ci_task_bootstrap": (
            _bootstrap_task_ci(
                absolute_rows,
                "candidate_normalized_net_score",
                config.grading.bootstrap_samples,
                config.grading.seed + 10,
            )
            if absolute_rows
            else None
        ),
    }
    sectors: dict[str, Any] = {}
    occupations: dict[str, Any] = {}
    for sector in sorted({row["sector"] for row in pairwise_rows}):
        sectors[sector] = _metrics(
            [row for row in pairwise_rows if row["sector"] == sector], config
        )
    for occupation in sorted({row["occupation"] for row in pairwise_rows}):
        occupations[occupation] = _metrics(
            [row for row in pairwise_rows if row["occupation"] == occupation], config
        )
    position = {
        "candidate_as_A": _metrics(
            [row for row in pairwise_rows if row["assignment"]["A"] == "candidate"], config
        ),
        "candidate_as_B": _metrics(
            [row for row in pairwise_rows if row["assignment"]["B"] == "candidate"], config
        ),
    }
    report = {
        "created_at": utc_now(),
        "run_id": run_dir.name,
        "judge_model": config.model.model,
        "judge_repeats": config.grading.repeats,
        "method": (
            "complete public-rubric scoring of randomized blinded candidate-vs-human-gold "
            "pairs; exact rubric point values are summed and the higher total wins"
        ),
        "comparability": {
            "target": "original OpenAI GDPval gold-set evaluation",
            "pairwise_target_aligned": True,
            "public_rubric_aligned": True,
            "public_rubric_release": "GDPval v2, 2026-02-10",
            "official_headline_human_decision_rule_reproduced": False,
            "three_generation_samples_aligned": config.agent.replicates == 3,
            "three_grades_per_sample_aligned": config.grading.repeats == 3,
            "this_report": "DeepSeek V4 Flash rubric-grader proxy",
            "leaderboard_comparable": False,
            "public_human_gold_task_coverage": len(
                {row["task_id"] for row in pairwise_rows}
            ),
            "full_task_count": 220,
            "dataset_revisions": run_manifest.get("dataset"),
            "dataset_reference_compatibility": run_manifest.get(
                "dataset_reference_compatibility"
            ),
            "reason": (
                "The original headline score uses blinded, occupation-matched human expert graders. "
                "The paper's experimental automated grader is also not DeepSeek, so model-judge "
                "agreement and calibration cannot be assumed equivalent. Exact v2 public-rubric "
                "point summation is an explicit local scoring rule, not a published reconstruction "
                "of the headline experts' decision rule. In addition, the public "
                "grading snapshot omits task-writer deliverables for some tasks; those tasks are "
                "reported only with absolute public-rubric scores and are excluded from pairwise "
                "win/tie/loss metrics. The public human gold also has no final-text field, while "
                "candidate final text must be retained as part of the deliverable, so perfect "
                "source blinding cannot be guaranteed."
            ),
        },
        "overall": overall,
        "absolute_public_rubric": absolute_rubric,
        "by_sector": sectors,
        "by_occupation": occupations,
        "position_diagnostics": position,
    }
    output = report_dir / "deepseek_grade_report.json"
    atomic_write_json(output, report)
    return output


def write_human_grading_template(run_dir: Path, config: Config) -> Path:
    output = run_dir / "reports" / "human_pairwise_grades_template.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "task_id",
                "replicate",
                "grader_id",
                "candidate_verdict",
                "notes",
            ]
        )
        for replicate in range(1, config.agent.replicates + 1):
            tasks_dir = run_dir / f"replicate_{replicate:03d}" / "tasks"
            if not tasks_dir.exists():
                continue
            for task_root in sorted(path for path in tasks_dir.iterdir() if path.is_dir()):
                if latest_successful_attempt(task_root) is not None:
                    writer.writerow([task_root.name, replicate, "", "", ""])
    return output
