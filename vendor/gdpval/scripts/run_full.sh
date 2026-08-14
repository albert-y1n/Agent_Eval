#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv run gdpval --config config/paper_main.yaml reproduce "$@"
