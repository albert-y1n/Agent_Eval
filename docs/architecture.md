# Unified Agent Evaluation Architecture

## Decision

Use `Agent-eval` as a thin control plane, while keeping each benchmark's native
environment and grader as the source of truth. Claude Code is a replaceable agent
harness where requested; it is not used to rewrite benchmark scoring.

NeMo-Gym and Stirrup are not part of the scoring path. A distributed executor can
be added later below the control plane, but task preparation, environment contracts,
and native graders stay inside benchmark adapters.

## Non-negotiable run contract

- Generation model: `deepseek-v4-flash`.
- Every supported model transport must send `reasoning_effort=max` (or the
  Anthropic-compatible `output_config.effort=max` equivalent).
- Source revisions, dataset revisions, harness versions, commands, and environment
  invariants are recorded in `manifest.json` and `doctor.json`.
- A benchmark score is reportable only when the adapter's native invariants pass.
- A task receives a fresh isolated environment unless the official benchmark defines
  a different lifecycle.
- APEX-Agents trajectories are evaluation-only and must never be exported as SFT.

## Layers

```text
YAML run spec
    |
    v
Strict config + alignment validation
    |
    v
Run controller: prepare -> doctor -> execute -> normalize -> audit
    |
    +---------------- benchmark adapter ----------------+
    |                                                    |
    v                                                    v
Agent harness                                      Native grader
(Claude Code / official loop)                      (never normalized away)
    |                                                    |
    +---------- official task environment ---------------+
                         |
                         v
        native artifacts + canonical trajectory + review
```

The common abstraction is the run lifecycle and artifact schema, not a forced
common agent loop or common judge.

## Benchmark mapping

| Benchmark | Agent harness | Environment | Score authority | Alignment boundary |
|---|---|---|---|---|
| AutomationBench | Official Verifiers/StatefulToolEnv loop | Official public GitHub setup | Native state assertions and `task_completed_correctly` | Public 600-task subset; model endpoint and effort are the requested changes |
| Workspace-Bench | Official ClaudeCode adapter | Official task workspace in a fresh constrained container | Official rubric `agent_as_a_judge.py` | Complete official Lite 100-task split; generation and judge both use the requested model |
| WorkBuddy-Bench | Official CcAgent/Claude Code path through Harbor | Official task images and lifecycle | Official native verifier | Complete Code track, 80 tasks × 3 attempts; harness, environment, and verifier remain native |
| GDPval | Claude Code in a tool-rich isolated container | Runtime adapted from the public Inspect GDPval environment | Public rubric plus public human-gold A/B comparison | Controlled public reproduction, not an OpenAI headline score and not Artificial Analysis methodology |
| APEX-Agents | Claude Code connected only to the official HTTP MCP gateway; local, web, orchestration, and subagent tools denied | Fresh official Archipelago environment container per task | Official snapshot helpers, output-LLM verifier, and scoring config | Claude Code replaces the example React Toolbelt loop; environment and grading remain official |

AutomationBench result wording:

> Evaluated on the 600-task public subset, following the official GitHub setup in all other respects.

## Configuration boundary

One YAML file specifies:

- immutable run ID and mode;
- pinned model preset and effort;
- harness family, implementation, and version;
- benchmark source revision and dataset revision;
- task selection and official benchmark settings;
- concurrency, retry, resume, audit, and SFT policy.

Adapters fail closed when a setting would invalidate the intended comparison. A
completed run ID cannot be reused with a changed configuration.

## Execution and concurrency

Concurrency is adapter-owned because the unit of isolation differs by benchmark:

- AutomationBench: native task concurrency inside the official runner;
- Workspace-Bench: one fresh task container per worker;
- WorkBuddy-Bench: Harbor shard/task concurrency;
- GDPval: independent replicate/task sandboxes;
- APEX-Agents: one Archipelago container and MCP gateway per task worker.

The checked-in production settings are AutomationBench at concurrency 6,
APEX-Agents at 4, Workspace-Bench-Lite at 4, WorkBuddy Code at 6, and GDPval at 3.
These are operational settings, not scoring changes. They should be raised only
after measuring API rate limits, Docker image/build pressure, memory, disk I/O, and
per-task isolation. Docker is an execution resource, not the global scheduler
abstraction.

Host inspection on 2026-08-13 found 32 CPUs and 60.4 GiB RAM, with no explicit
daemon-level maximum for concurrent containers or builds. The practical limits are
per-task memory/CPU, API rate limits, BuildKit and registry throughput, and disk I/O.
The containerd snapshotter also has a host-specific Compose image-mount filename
limit; WorkBuddy therefore exports the exact pinned harness image filesystem once
and bind-mounts those bytes read-only.

AutomationBench installs the exact locked dependency graph by running
`uv export --locked` followed by `uv pip sync`. This avoids rewriting the official
`uv.lock`; doctor and result validation both require the source worktree to remain
pristine.

For many checkpoints, add a matrix launcher above the existing YAML runner. It
expands `(checkpoint, benchmark, seed/replicate)` into immutable run specs and uses
resource pools such as `api_slots`, `docker_slots`, `cpu`, and `memory`. This avoids
letting one Docker-heavy benchmark starve all others while preserving each adapter's
native internal concurrency.

Disk is a separate schedulable resource. APEX deduplicates its 33 immutable world
archives through the Hugging Face cache. For the 480-task run, initial and final
snapshot bytes are deleted only after the official grader completes. Each task keeps
their SHA-256, byte size, source revision/path, grading output, verifier input, and
trajectory in `snapshot_manifest.json`; the smoke setting exercises this same
post-grading cleanup path.

DeepSeek currently rejects the `response_format` transport field used by the
reference APEX Gemini judge. The adapter therefore omits only that unsupported field
for `deepseek/*`. The official JSON instructions, Pydantic parsing/retries, rubric
construction, verifier implementation, and scoring configuration are unchanged.

## Artifact contract

Every run writes:

- `manifest.json`: source/config pins, alignment claim, status, and native result;
- `doctor.json`: endpoint probes, tool availability, and benchmark invariants;
- `raw/`: untouched benchmark-native commands, logs, snapshots, deliverables, and scores;
- `trajectories/`: common JSON plus event JSONL for analysis;
- `review/`: readable trace and audit report;
- `sft/`: only when the benchmark license/policy permits training export.

PDF, spreadsheet, slide, audio, video, and other deliverables remain binary files in
`raw/`. The canonical trajectory references them; it does not flatten them into text.
Multimodal graders must receive the original artifacts through the benchmark-native
path.

## Rollout plan

1. Pass one pinned smoke task for every adapter and inspect both native and normalized
   artifacts. Every trajectory audit must pass; dangling native tool calls are
   represented explicitly as `not_executed` tool results rather than silently dropped.
2. Freeze resolved dataset revisions and container/harness versions.
3. Run the five immutable YAMLs under `configs/runs/` with resume enabled.
4. Add checkpoint-matrix expansion and resource-aware queueing after the baseline
   runs are reproducible.
5. Add NeMo-Gym only if multi-node rollout/training integration becomes necessary;
   keep it below this adapter contract. Use Stirrup only for benchmarks whose native
   environment already fits its task model without changing grading semantics.
