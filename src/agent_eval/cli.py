from __future__ import annotations

import argparse
import json

from .config import load_config
from .paths import RunPaths
from .runner import doctor, normalize, prepare, run


def _load(config_path: str) -> tuple[object, RunPaths]:
    config, path = load_config(config_path)
    paths = RunPaths.from_config(config, path)
    return config, paths


def main() -> None:
    parser = argparse.ArgumentParser(prog="agent-eval")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "doctor", "run", "normalize"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--config", "-c", required=True)
    args = parser.parse_args()
    config, paths = _load(args.config)
    if args.command == "prepare":
        value = prepare(config, paths)
    elif args.command == "doctor":
        value = doctor(config, paths)
    elif args.command == "normalize":
        value = normalize(config, paths)
    else:
        value = run(config, paths)
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
