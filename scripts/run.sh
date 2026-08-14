#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${1:-}"

usage() {
  cat >&2 <<'EOF'
usage: ./scripts/run.sh BENCHMARK
       ./scripts/run.sh path/to/config.yaml

BENCHMARK:
  automationbench | apex-agents | workspace-bench | workbuddy | gdpval
EOF
  exit 2
}

[[ $# -eq 1 ]] || usage

case "$TARGET" in
  automationbench) CONFIG="configs/runs/automationbench-public-600.yaml" ;;
  apex | apex-agents) CONFIG="configs/runs/apex-agents-full-480.yaml" ;;
  workspace | workspace-bench) CONFIG="configs/runs/workspace-bench-lite-100.yaml" ;;
  workbuddy) CONFIG="configs/runs/workbuddy-code-80.yaml" ;;
  gdpval) CONFIG="configs/runs/gdpval-public-220.yaml" ;;
  *.yaml | *.yml) CONFIG="$TARGET" ;;
  *) usage ;;
esac

cd "$ROOT"
[[ "$(uname -s)" == "Linux" ]] || { echo "error: Linux is required" >&2; exit 1; }
command -v uv >/dev/null 2>&1 || { echo "error: uv is required" >&2; exit 1; }
[[ -f "$CONFIG" ]] || { echo "error: config not found: $CONFIG" >&2; exit 1; }
[[ -n "${DEEPSEEK_API_KEY:-}" ]] || { echo "error: DEEPSEEK_API_KEY is not set" >&2; exit 1; }

if [[ "$CONFIG" == *apex-agents* && -z "${HF_TOKEN:-}" ]]; then
  echo "error: HF_TOKEN is required for APEX-Agents" >&2
  exit 1
fi

uv sync --locked --dev
exec uv run agent-eval run --config "$CONFIG"
