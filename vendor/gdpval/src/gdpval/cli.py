from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from .analysis import audit_trajectories, build_trajectory_index
from .config import Config, config_from_dict, load_config, load_dotenv, require_api_key
from .dataset import (
    download_all,
    load_active_snapshots,
    reference_snapshot_compatibility,
    snapshot_dict,
    task_records,
    validate_generation_dataset,
    validate_grading_dataset,
)
from .deepseek import DeepSeekResponsesClient
from .grading import grade_run, write_grade_report, write_human_grading_template
from .human_review import create_human_review_packets, report_human_results
from .run import run_batch
from .sandbox import build_image, docker_available, image_digest, image_exists
from .submission import export_all_submissions


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _config_path(value: str, root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _resolve_run(value: str, config: Config, root: Path) -> Path:
    path = Path(value)
    if path.is_dir():
        return path.resolve()
    output_root = Path(config.output.root)
    if not output_root.is_absolute():
        output_root = root / output_root
    candidate = output_root / value
    if not candidate.is_dir():
        raise FileNotFoundError(f"run directory not found: {value}")
    return candidate.resolve()


def _config_for_run(run_dir: Path, fallback: Config) -> Config:
    path = run_dir / "run_manifest.json"
    if not path.exists():
        return fallback
    manifest = json.loads(path.read_text(encoding="utf-8"))
    raw = manifest.get("config")
    return config_from_dict(raw) if isinstance(raw, dict) else fallback


def _with_overrides(config: Config, args: argparse.Namespace) -> Config:
    agent = config.agent
    if getattr(args, "replicates", None) is not None:
        agent = replace(agent, replicates=args.replicates)
    if getattr(args, "concurrency", None) is not None:
        agent = replace(agent, concurrency=args.concurrency)
    if getattr(args, "profile", None) is not None:
        agent = replace(agent, profile=args.profile)
    return replace(config, agent=agent)


def doctor(config: Config, root: Path, online: bool) -> tuple[dict[str, Any], bool]:
    checks: dict[str, Any] = {}
    ok = True
    for package in ("httpx", "huggingface-hub", "pyarrow", "PyYAML"):
        try:
            checks[f"package:{package}"] = {
                "ok": True,
                "version": importlib.metadata.version(package),
            }
        except importlib.metadata.PackageNotFoundError:
            checks[f"package:{package}"] = {"ok": False, "error": "not installed"}
            ok = False
    docker_ok, detail = docker_available()
    checks["docker"] = {"ok": docker_ok, "detail": detail}
    ok &= docker_ok
    exists = image_exists(config.sandbox.image) if docker_ok else False
    checks["docker_image"] = {
        "ok": exists,
        "image": config.sandbox.image,
        "digest": image_digest(config.sandbox.image) if exists else None,
    }
    ok &= exists
    try:
        snapshots = load_active_snapshots(root)
        dataset_checks: dict[str, Any] = {}
        for role, snapshot in snapshots.items():
            rows = task_records(snapshot, config.dataset.split)
            missing_files: list[str] = []
            for row in rows:
                paths = row.reference_files
                if role == "grading":
                    paths = (*paths, *row.deliverable_files)
                for relative in paths:
                    if not (snapshot.path / relative).is_file():
                        missing_files.append(f"{row.task_id}:{relative}")
            generation_leak_free: bool | None = None
            grading_summary: dict[str, int] | None = None
            if role == "generation":
                try:
                    validate_generation_dataset(rows)
                    generation_leak_free = True
                except Exception:
                    generation_leak_free = False
            else:
                try:
                    grading_summary = validate_grading_dataset(rows)
                except Exception:
                    grading_summary = None
            gold_tasks = sum(bool(row.deliverable_files) for row in rows)
            configured_revision = (
                config.dataset.generation_revision
                if role == "generation"
                else config.dataset.grading_revision
            )
            revision_matches = (
                snapshot.requested_revision == configured_revision
                and snapshot.resolved_revision == configured_revision
            )
            role_ok = (
                len(rows) == 220
                and not missing_files
                and (role == "grading" or generation_leak_free is True)
                and (role == "generation" or grading_summary is not None)
                and revision_matches
            )
            dataset_checks[role] = {
                "ok": role_ok,
                "rows": len(rows),
                "missing_files": len(missing_files),
                "generation_leak_free": generation_leak_free,
                "grading_validation": grading_summary,
                "configured_revision": configured_revision,
                "revision_matches_config": revision_matches,
                "tasks_with_public_human_gold": gold_tasks if role == "grading" else None,
                "tasks_without_public_human_gold": (
                    len(rows) - gold_tasks if role == "grading" else None
                ),
                **snapshot_dict(snapshot),
            }
            ok &= role_ok
        dataset_checks["reference_snapshot_compatibility"] = (
            reference_snapshot_compatibility(
                snapshots["generation"], snapshots["grading"], config.dataset.split
            )
        )
        checks["dataset"] = dataset_checks
    except Exception as exc:
        checks["dataset"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        ok = False
    key_present = bool(os.environ.get(config.model.api_key_env, "").strip())
    checks["api_key"] = {"ok": key_present, "env": config.model.api_key_env}
    ok &= key_present
    if online and key_present:
        try:
            with DeepSeekResponsesClient(config.model, require_api_key(config)) as client:
                models = client.list_models()
            ids = sorted(
                value["id"]
                for value in models.get("data", [])
                if isinstance(value, dict) and isinstance(value.get("id"), str)
            )
            model_ok = config.model.model in ids
            checks["deepseek_online"] = {
                "ok": model_ok,
                "requested_model": config.model.model,
                "available_models": ids,
            }
            ok &= model_ok
        except Exception as exc:
            checks["deepseek_online"] = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
            ok = False
    return {"ok": bool(ok), "checks": checks}, bool(ok)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gdpval",
        description="GDPval reproduction using DeepSeek V4 Flash with full trajectory retention",
    )
    parser.add_argument("--config", default="config/paper_main.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    doctor_parser = sub.add_parser("doctor", help="check dependencies, data, Docker, and API")
    doctor_parser.add_argument("--online", action="store_true")

    sub.add_parser("download", help="download and pin generation and grading snapshots")
    build = sub.add_parser("build-image", help="build the paper-compatible Docker image")
    build.add_argument("--pull", action="store_true")

    run = sub.add_parser("run", help="run generation; safe to resume with the same run id")
    run.add_argument("--run-id")
    run.add_argument("--task-id", action="append", default=[])
    run.add_argument("--limit", type=int)
    run.add_argument("--occupation")
    run.add_argument("--replicates", type=int)
    run.add_argument("--concurrency", type=int)
    run.add_argument("--profile", choices=["paper_main", "paper_elicited"])
    run.add_argument("--force", action="store_true")

    export = sub.add_parser("export", help="create one HF-compatible submission per replicate")
    export.add_argument("--run", required=True)

    grade = sub.add_parser("grade", help="run the DeepSeek proxy pairwise grader")
    grade.add_argument("--run", required=True)
    grade.add_argument("--force", action="store_true")

    report = sub.add_parser("report", help="refresh reports and trajectory integrity audit")
    report.add_argument("--run", required=True)

    packets = sub.add_parser(
        "human-packets", help="make blinded A/B packets for occupation-matched human graders"
    )
    packets.add_argument("--run", required=True)

    human = sub.add_parser("human-report", help="score completed blinded human-review CSV")
    human.add_argument("--run", required=True)
    human.add_argument("--results-csv", required=True)
    human.add_argument("--confirm-blinded", action="store_true")
    human.add_argument("--confirm-occupation-matched", action="store_true")

    reproduce = sub.add_parser("reproduce", help="run generation, export, proxy grade, and reports")
    reproduce.add_argument("--run-id")
    reproduce.add_argument("--task-id", action="append", default=[])
    reproduce.add_argument("--limit", type=int)
    reproduce.add_argument("--occupation")
    reproduce.add_argument("--replicates", type=int)
    reproduce.add_argument("--concurrency", type=int)
    reproduce.add_argument("--profile", choices=["paper_main", "paper_elicited"])
    reproduce.add_argument("--force", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    root = project_root()
    load_dotenv(root / ".env")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(_config_path(args.config, root))
        command = args.command
        if command == "doctor":
            result, ok = doctor(config, root, args.online)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            raise SystemExit(0 if ok else 1)
        if command == "download":
            snapshots = download_all(config, root)
            print(
                json.dumps(
                    {name: snapshot_dict(value, root) for name, value in snapshots.items()},
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        if command == "build-image":
            build_image(config, root, pull=args.pull)
            print(json.dumps(image_digest(config.sandbox.image), indent=2))
            return
        if command == "run":
            config = _with_overrides(config, args)
            run_dir = run_batch(
                config=config,
                project_root=root,
                run_id=args.run_id,
                task_ids=set(args.task_id) or None,
                limit=args.limit,
                occupation=args.occupation,
                force=args.force,
            )
            snapshots = load_active_snapshots(root)
            submissions = export_all_submissions(
                run_dir=run_dir,
                generation_snapshot=snapshots["generation"],
                config=config,
            )
            index = build_trajectory_index(run_dir)
            print(
                json.dumps(
                    {
                        "run": str(run_dir),
                        "submissions": [str(path) for path in submissions],
                        "trajectory_index": str(index),
                    },
                    indent=2,
                )
            )
            return
        if command in {"export", "grade", "report", "human-packets", "human-report"}:
            run_dir = _resolve_run(args.run, config, root)
            config = _config_for_run(run_dir, config)
            if command == "export":
                snapshots = load_active_snapshots(root)
                paths = export_all_submissions(
                    run_dir=run_dir,
                    generation_snapshot=snapshots["generation"],
                    config=config,
                )
                print("\n".join(str(path) for path in paths))
            elif command == "grade":
                path = grade_run(
                    run_dir=run_dir,
                    project_root=root,
                    config=config,
                    force=args.force,
                )
                build_trajectory_index(run_dir)
                print(path)
            elif command == "report":
                report_path = write_grade_report(run_dir=run_dir, config=config)
                template = write_human_grading_template(run_dir, config)
                index = build_trajectory_index(run_dir)
                audit = audit_trajectories(run_dir)
                print(
                    json.dumps(
                        {
                            "deepseek_report": str(report_path),
                            "human_template": str(template),
                            "trajectory_index": str(index),
                            "trajectory_audit": audit,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                if not audit["ok"]:
                    raise SystemExit(2)
            elif command == "human-packets":
                print(create_human_review_packets(run_dir=run_dir, project_root=root, config=config))
            else:
                output = report_human_results(
                    run_dir=run_dir,
                    results_csv=Path(args.results_csv),
                    config=config,
                    confirmed_blinded=args.confirm_blinded,
                    confirmed_occupation_matched=args.confirm_occupation_matched,
                )
                print(output)
            return
        if command == "reproduce":
            config = _with_overrides(config, args)
            # Download/build are explicit prerequisites so a long benchmark never silently
            # changes its dataset snapshot or container image.
            run_dir = run_batch(
                config=config,
                project_root=root,
                run_id=args.run_id,
                task_ids=set(args.task_id) or None,
                limit=args.limit,
                occupation=args.occupation,
                force=args.force,
            )
            snapshots = load_active_snapshots(root)
            export_all_submissions(
                run_dir=run_dir,
                generation_snapshot=snapshots["generation"],
                config=config,
            )
            grade_run(run_dir=run_dir, project_root=root, config=config, force=args.force)
            create_human_review_packets(run_dir=run_dir, project_root=root, config=config)
            index = build_trajectory_index(run_dir)
            audit = audit_trajectories(run_dir)
            print(
                json.dumps(
                    {"run": str(run_dir), "trajectory_index": str(index), "audit": audit},
                    indent=2,
                )
            )
            if not audit["ok"]:
                raise SystemExit(2)
            return
        parser.error(f"unhandled command: {command}")
    except KeyboardInterrupt:
        print("Interrupted; task/run status and trajectories were flushed for resume.", file=sys.stderr)
        raise SystemExit(130) from None
    except SystemExit:
        raise
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
