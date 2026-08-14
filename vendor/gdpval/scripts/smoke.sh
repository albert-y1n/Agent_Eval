#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv run gdpval --config config/smoke.yaml reproduce \
  --task-id a328feea-47db-4856-b4be-2bdc63dd88fb \
  --run-id smoke-deepseek-v4-flash-public-rubric-v2
