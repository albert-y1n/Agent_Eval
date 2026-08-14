from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from .config import Config
from .dataset import (
    join_generation_and_grading,
    load_active_snapshots,
    stage_files,
    task_records,
)
from .grading import _metrics
from .run import latest_successful_attempt
from .trajectory import atomic_write_json, utc_now


def _candidate_as_a(seed: int, task_id: str, replicate: int) -> bool:
    value = hashlib.sha256(f"human:{seed}:{task_id}:{replicate}".encode()).digest()[0]
    return bool(value & 1)


def _link_or_copy_tree(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        return
    for item in sorted(source.rglob("*")):
        relative = item.relative_to(source)
        target = destination / relative
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif item.is_symlink() or not item.is_file():
            raise ValueError(f"unsafe deliverable file: {item}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(item, target)
            except OSError:
                shutil.copy2(item, target)


def create_human_review_packets(
    *, run_dir: Path, project_root: Path, config: Config
) -> Path:
    snapshots = load_active_snapshots(project_root)
    generation = task_records(snapshots["generation"], config.dataset.split)
    grading = task_records(snapshots["grading"], config.dataset.split)
    pairs = join_generation_and_grading(generation, grading)
    selected_ids = set(
        json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))["selection"][
            "task_ids"
        ]
    )
    output = run_dir / "human_review"
    if output.exists():
        shutil.rmtree(output)
    packets = output / "packets"
    packets.mkdir(parents=True)
    answer_key: dict[str, Any] = {}
    result_rows: list[list[Any]] = []
    available_gold_task_ids: set[str] = set()
    missing_gold_task_ids: set[str] = set()

    for replicate in range(1, config.agent.replicates + 1):
        for generation_task, gold_task in pairs:
            if generation_task.task_id not in selected_ids:
                continue
            if not gold_task.deliverable_files:
                missing_gold_task_ids.add(generation_task.task_id)
                continue
            available_gold_task_ids.add(generation_task.task_id)
            task_root = (
                run_dir
                / f"replicate_{replicate:03d}"
                / "tasks"
                / generation_task.task_id
            )
            candidate_attempt = latest_successful_attempt(task_root)
            if candidate_attempt is None:
                continue
            packet_id = f"{generation_task.task_id}__r{replicate:03d}"
            packet_dir = packets / packet_id
            packet_dir.mkdir()
            reference_dir = packet_dir / "reference_files"
            human_dir = packet_dir / "_human_staging"
            stage_files(
                snapshots["generation"],
                generation_task.reference_files,
                reference_dir,
                prefix="reference_files",
                flatten_hash_directory=True,
            )
            stage_files(
                snapshots["grading"],
                gold_task.deliverable_files,
                human_dir,
                prefix="deliverable_files",
                flatten_hash_directory=True,
            )
            candidate_dir = candidate_attempt / "deliverable_files"
            candidate_text_path = candidate_attempt / "final.txt"
            candidate_text = (
                candidate_text_path.read_text(encoding="utf-8")
                if candidate_text_path.exists()
                else ""
            )
            candidate_a = _candidate_as_a(
                config.grading.seed, generation_task.task_id, replicate
            )
            if candidate_a:
                _link_or_copy_tree(candidate_dir, packet_dir / "deliverable_A")
                _link_or_copy_tree(human_dir, packet_dir / "deliverable_B")
                (packet_dir / "deliverable_A_text.txt").write_text(
                    candidate_text, encoding="utf-8"
                )
                (packet_dir / "deliverable_B_text.txt").write_text("", encoding="utf-8")
                assignment = {"A": "candidate", "B": "human"}
            else:
                _link_or_copy_tree(human_dir, packet_dir / "deliverable_A")
                _link_or_copy_tree(candidate_dir, packet_dir / "deliverable_B")
                (packet_dir / "deliverable_A_text.txt").write_text("", encoding="utf-8")
                (packet_dir / "deliverable_B_text.txt").write_text(
                    candidate_text, encoding="utf-8"
                )
                assignment = {"A": "human", "B": "candidate"}
            shutil.rmtree(human_dir)
            task_md = f"""# GDPval blinded pairwise review

Packet ID: `{packet_id}`
Sector: {generation_task.sector}
Occupation: {generation_task.occupation}

## Task

{generation_task.prompt}

## Rubric

{gold_task.rubric_pretty}

## Review instruction

Inspect `reference_files/`, both deliverable folders, and both deliverable-text files.
Choose A, B, or tie based on overall professional quality and the rubric. Do not try to
identify which submission is human or AI. Record the result in the root `results.csv`.
"""
            (packet_dir / "TASK.md").write_text(task_md, encoding="utf-8")
            answer_key[packet_id] = {
                "task_id": generation_task.task_id,
                "replicate": replicate,
                "sector": generation_task.sector,
                "occupation": generation_task.occupation,
                "assignment": assignment,
            }
            for grader_slot in range(1, 4):
                result_rows.append([packet_id, grader_slot, "", "", ""])

    atomic_write_json(output / "answer_key.json", answer_key)
    packet_manifest = {
        "created_at": utc_now(),
        "selected_tasks": len(selected_ids),
        "selected_tasks_with_public_human_gold": len(available_gold_task_ids),
        "selected_tasks_without_public_human_gold": len(missing_gold_task_ids),
        "missing_public_human_gold_task_ids": sorted(missing_gold_task_ids),
        "replicates": config.agent.replicates,
        "full_protocol_packets": len(selected_ids) * config.agent.replicates,
        "available_public_gold_packets": len(answer_key),
    }
    atomic_write_json(output / "packet_manifest.json", packet_manifest)
    with (output / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["packet_id", "grader_slot", "grader_id", "winner", "notes"])
        writer.writerows(result_rows)
    protocol = """# GDPval human-review protocol

For a headline-protocol result, each row must be graded blindly by an experienced professional
from the same occupation as the task. The grader sees the task, reference files, rubric, two
anonymized deliverables, and their final text, then records `A`, `B`, or `tie`. Keep
`answer_key.json` inaccessible to graders until all judgments are locked. Each packet must be
graded by three independent occupation-matched experts using the three pre-created grader slots.

Packets are created only where the pinned public v2 snapshot includes a task-writer deliverable.
`packet_manifest.json` records missing public-gold coverage. Missing tasks can never be represented
by an empty directory or counted as a human comparison.
"""
    (output / "README.md").write_text(protocol, encoding="utf-8")
    return output


def report_human_results(
    *,
    run_dir: Path,
    results_csv: Path,
    config: Config,
    confirmed_blinded: bool,
    confirmed_occupation_matched: bool,
) -> Path:
    review_root = run_dir / "human_review"
    answer_key = json.loads((review_root / "answer_key.json").read_text(encoding="utf-8"))
    packet_manifest_path = review_root / "packet_manifest.json"
    packet_manifest = (
        json.loads(packet_manifest_path.read_text(encoding="utf-8"))
        if packet_manifest_path.is_file()
        else {}
    )
    rows: list[dict[str, Any]] = []
    with results_csv.open("r", encoding="utf-8", newline="") as handle:
        for line, raw in enumerate(csv.DictReader(handle), start=2):
            packet_id = (raw.get("packet_id") or "").strip()
            if not packet_id:
                continue
            if packet_id not in answer_key:
                raise ValueError(f"unknown packet_id at CSV line {line}: {packet_id}")
            winner = (raw.get("winner") or "").strip()
            if winner not in {"A", "B", "tie"}:
                raise ValueError(f"winner must be A, B, or tie at CSV line {line}")
            grader_id = (raw.get("grader_id") or "").strip()
            if not grader_id:
                raise ValueError(f"grader_id is required at CSV line {line}")
            key = answer_key[packet_id]
            if winner == "tie":
                verdict = "tie"
            elif key["assignment"][winner] == "candidate":
                verdict = "win"
            else:
                verdict = "loss"
            rows.append(
                {
                    "packet_id": packet_id,
                    "task_id": key["task_id"],
                    "replicate": key["replicate"],
                    "sector": key["sector"],
                    "occupation": key["occupation"],
                    "grader_id": grader_id,
                    "winner": winner,
                    "candidate_verdict": verdict,
                    "notes": raw.get("notes") or "",
                }
            )
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    selected_task_count = int(manifest["selection"]["task_count"])
    full_protocol_packets = selected_task_count * config.agent.replicates
    available_public_gold_packets = int(
        packet_manifest.get("available_public_gold_packets", len(answer_key))
    )
    by_packet: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_packet.setdefault(row["packet_id"], []).append(row)
    exactly_three_independent = bool(by_packet) and all(
        len(packet_rows) == 3
        and len({row["grader_id"] for row in packet_rows}) == 3
        for packet_rows in by_packet.values()
    )
    complete_available_packet_set = (
        len(by_packet) == available_public_gold_packets == len(answer_key)
        and set(by_packet) == set(answer_key)
    )
    full_220_task_protocol_coverage = (
        selected_task_count == 220
        and available_public_gold_packets == full_protocol_packets == 220 * config.agent.replicates
    )
    report = {
        "created_at": utc_now(),
        "run_id": run_dir.name,
        "method": "rubric-guided blinded human pairwise review against human deliverables",
        "protocol_confirmations": {
            "blinded": confirmed_blinded,
            "occupation_matched_experts": confirmed_occupation_matched,
        },
        "coverage": {
            "selected_tasks": selected_task_count,
            "full_protocol_packets": full_protocol_packets,
            "available_public_gold_packets": available_public_gold_packets,
            "available_packets": len(answer_key),
            "graded_packets": len(by_packet),
            "exactly_three_unique_graders_per_packet": exactly_three_independent,
            "complete_available_packet_set": complete_available_packet_set,
            "full_220_task_protocol_coverage": full_220_task_protocol_coverage,
            "missing_public_human_gold_task_ids": packet_manifest.get(
                "missing_public_human_gold_task_ids", []
            ),
        },
        "leaderboard_comparable": (
            confirmed_blinded
            and confirmed_occupation_matched
            and exactly_three_independent
            and complete_available_packet_set
            and full_220_task_protocol_coverage
        ),
        "overall": _metrics(rows, config),
    }
    report_dir = run_dir / "reports"
    report_dir.mkdir(exist_ok=True)
    output = report_dir / "human_grade_report.json"
    atomic_write_json(output, report)
    with (report_dir / "human_judgments.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return output
