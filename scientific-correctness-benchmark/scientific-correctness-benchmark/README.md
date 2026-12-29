# scientific-correctness-benchmark

Beyond Software Correctness: Constraint-Aware Verification of AI-Generated Scientific Code.
A model agnostic pilot on the Fisher-KPP equation. The scientific verification layer (verification/) imports no
model code. Models are selected only through configs/models.yaml. Status: pilot implemented and locally validated.
No model has been evaluated yet and no results are claimed.

## Quick start
    pip install -e ".[dev]"
    make generate      # variants, thresholds
    make test          # 13 tests, about 1 minute
    make dry-run       # stub model, no network, no cost
    make natural-dry-run

## Evaluate a model (paid, needs your approval)
    export ANTHROPIC_API_KEY=...        # never commit keys
    pip install -e ".[anthropic]"
    # edit configs/models.yaml: model_id and price_per_mtok for entry "claude"
    python -m experiments.run_pilot --model claude --reps 1 --limit 3 --yes-paid --out results/claude_smoke
    python -m experiments.run_pilot --model claude --reps 5 --yes-paid --out results/claude
    python -m experiments.analyze results/claude
    python -m experiments.natural_errors --model claude --n 20 --yes-paid --out results/claude_natural

Add GPT, Gemini (compat endpoint), Nemotron, Qwen by adding entries with adapter openai_compat.
See docs/methodology.md and docs/limitations.md.

## Computational library evaluation

The exploratory [library evaluation](docs/library_evaluation.md) includes NumPy and SciPy PDE solvers,
plus uniform and spatial Fisher-KPP ML experiments using JAX, PyTorch, and PhysicsNeMo. These are
implementation-level experiments, not a general library ranking. PETSc and full JAX/PhysicsNeMo spatial
solver integrations remain unimplemented. Results are local exploratory runs, not headline benchmark claims.

## Provider-independent experiment orchestration

The orchestration branch keeps manual Claude, Anthropic API, Copilot CLI, and mock results in separate provider directories under `results/orchestration/<provider>/`. Existing manual responses remain under `manual/responses/` and are never overwritten by automated providers.

### Default dry-run commands (PowerShell)

    python -m experiments.orchestrator status
    python -m experiments.orchestrator run --provider mock --mock-mode correct-control --pid p0003
    python -m experiments.orchestrator score --provider mock
    python -m experiments.orchestrator report
    python -m experiments.orchestrator capabilities

Mock responses are isolated and must never be copied into real-provider cohorts.

### Live-request controls

Live execution is disabled by default. Paid providers require both `--live` and `--approve-live`, plus positive request and cost limits:

    python -m experiments.orchestrator run --provider anthropic-api --live --approve-live --model REPLACE_WITH_MODEL_ID --max-requests 1 --max-usd 1.00 --pid p0003

Never enable paid overages. Interruption records are persisted in `execution_state.json`; the CLI does not automatically resubmit interrupted or in-progress requests.

### Resume semantics

Resume is explicit and requires prompt IDs. It never silently retries an interrupted paid request:

    python -m experiments.orchestrator resume --provider mock --pid p0076
    python -m experiments.orchestrator resume --provider anthropic-api --approve-live --pid p0076

For Anthropic, inspect `results/orchestration/anthropic-api/execution_state.json` and response existence before approving a retry.

### Existing manual Claude workflow

Manual responses remain an explicit clipboard workflow. Save raw text verbatim under `manual/responses/<pid>.txt` and run:

    python -m experiments.manual_score

The hardened Docker candidate image `scientific-correctness-benchmark:audit-candidate` is required for every candidate execution.
