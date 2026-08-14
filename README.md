# Agent Eval

`Agent Eval` is a fidelity-first control plane for heterogeneous agent benchmarks.
It unifies configuration, preparation, execution, resume behavior, manifests, and
trajectory review while leaving each benchmark's native environment and grader in
charge of the score.

The checked-in experiment contract is intentionally strict:

- generation model: `deepseek-v4-flash`;
- reasoning setting: `reasoning_effort=max` (a project requirement, not a claim
  about every benchmark's official model setting);
- immutable source and dataset revisions;
- benchmark-native scoring wherever the public benchmark provides it;
- fail-closed validation when a requested setting would invalidate the stated
  comparison.

See [docs/architecture.md](docs/architecture.md) for the adapter boundaries and
alignment claims.

## One-command reproduction

Host prerequisites:

- Linux, Git, Python 3.12 or newer, and [`uv`](https://docs.astral.sh/uv/);
- Docker with access to the daemon for APEX-Agents, Workspace-Bench, WorkBuddy,
  and GDPval;
- Node.js and npm for Claude Code based harnesses;
- enough local disk for benchmark repositories, images, and task snapshots.

Clone the repository, export credentials in the current shell, and invoke the
single launcher. `run.sh` installs the locked control-plane environment; each
adapter then prepares its own pinned source, dataset, image, and native harness.

```bash
git clone git@github.com:albert-y1n/Agent_Eval.git
cd Agent_Eval

export DEEPSEEK_API_KEY='<your DeepSeek key>'
export HF_TOKEN='<your Hugging Face token>'  # required only by APEX-Agents

./scripts/run.sh automationbench
```

Credentials are read only from the process environment. Do not put them in YAML,
`.env`, manifests, or command-line arguments.

The five complete run specifications under `configs/runs/` are:

```bash
./scripts/run.sh automationbench  # public 600-task subset
./scripts/run.sh apex-agents      # public 480-task set
./scripts/run.sh workspace-bench  # official Workspace-Bench-Lite 100-task set
./scripts/run.sh workbuddy        # WorkBuddy Code 80 tasks × 3 attempts
./scripts/run.sh gdpval           # public 220 tasks × 3 samples × 3 judges
```

Re-running the same command resumes benchmark-native completed work under the same
immutable run ID. An active run is protected by a filesystem lock; a completed run
cannot be silently reused with a changed configuration.

The same launcher accepts any checked-in YAML, including smoke configurations:

```bash
./scripts/run.sh configs/smoke/automationbench.yaml
```

## Benchmark fidelity

| Benchmark | Harness | Score authority | Published scope |
|---|---|---|---|
| AutomationBench | Official Verifiers/`StatefulToolEnv` loop | Official state assertions and `task_completed_correctly` | Evaluated on the 600-task public subset, following the official GitHub setup in all other respects |
| APEX-Agents | Claude Code connected only to the official HTTP MCP gateway | Official snapshot helpers, output-LLM verifier, and scoring config | Claude Code replaces the example agent loop; environment and grader stay pinned |
| Workspace-Bench | Official Claude Code adapter | Official rubric judge | Complete official Lite 100-task split |
| WorkBuddy-Bench | Official CcAgent/Claude Code path through Harbor | Official native verifier | Complete Code track: 80 tasks, 3 attempts each |
| GDPval | Claude Code in a tool-rich isolated runtime | Public rubric plus public human-gold A/B proxy | 220 tasks, 3 samples and 3 judges; not the OpenAI headline score or GDPval-AA |

Important qualifications:

- GDPval's local DeepSeek rubric judge is a transparent public-rubric/human-gold
  proxy. The paper's headline evaluation used occupation-matched human experts, so
  this repository does not label the proxy as an official OpenAI headline score.
- APEX-Agents trajectories are evaluation-only. The adapter disables SFT export and
  they must not be used for training.
- Claude Code is a replaceable generation harness. It does not replace native
  benchmark graders.
- The source, dataset, image, harness, and model pins are recorded in each run's
  `manifest.json` and `doctor.json`.

The local GDPval reproduction package is vendored under `vendor/gdpval` because the
adapter depends on its auditable rubric, gold-comparison, dataset, and reporting
logic. Its MIT license and notice are preserved. Dataset files are downloaded from
the pinned upstream revisions into ignored `.cache/` storage and are never committed.

## Outputs

Every run is written to `runs/<run-id>/`:

```text
manifest.json          pinned config, source, alignment contract, and final result
doctor.json            dependency, endpoint, and benchmark-invariant checks
raw/                   untouched benchmark-native logs, scores, and deliverables
trajectories/          canonical JSON plus event JSONL
review/                readable traces and trajectory audits
sft/                   only when the benchmark permits training export
```

PDF, spreadsheet, slide, audio, video, and other deliverables remain as their
original binary artifacts in `raw/`; they are referenced rather than flattened into
text. `runs/`, caches, downloaded datasets, virtual environments, `.env` files, and
logs are ignored by Git.

## Manual lifecycle and validation

The explicit lifecycle is:

```bash
uv sync --locked --dev
uv run agent-eval prepare -c configs/smoke/automationbench.yaml
uv run agent-eval doctor -c configs/smoke/automationbench.yaml
uv run agent-eval run -c configs/smoke/automationbench.yaml
uv run agent-eval normalize -c configs/smoke/automationbench.yaml
```

Repository checks:

```bash
uv run ruff check src tests
uv run pytest -q
```
