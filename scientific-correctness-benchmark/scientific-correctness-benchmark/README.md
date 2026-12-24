# scientific-correctness-benchmark

Beyond Software Correctness: Constraint-Aware Verification of AI-Generated Scientific Code.
A model agnostic pilot on the Fisher-KPP equation. The scientific verification layer (verification/) imports no
model code. Models are selected only through configs/models.yaml. Status: pilot implemented and locally validated.
No reportable model results are claimed.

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

## Local Qwen and Llama

The `qwen_local` configuration targets Ollama at `http://127.0.0.1:11434/v1` using
`qwen2.5-coder:7b`. Install Ollama separately, start its local server, and download the model with
`ollama pull qwen2.5-coder:7b`. The `llama_local` entry is a template for an independently started
OpenAI-compatible server at port 8000; verify its model ID, access terms, and hardware requirements.
Install the OpenAI client with `python -m pip install -e ".[openai]"`. The adapter requires an API-key
environment variable even for a local Ollama server; a placeholder is sufficient for that endpoint.

For example, from this project directory in PowerShell, with the Docker sandbox available:

    $env:LOCAL_API_KEY = 'ollama-local-placeholder'
    python -m experiments.run_pilot --model qwen_local --reps 1 --max-attempts 1 --limit 3 --yes-paid --budget-usd 0.01 --reserve-usd 0.01 --out results/qwen-local-smoke
    python -m experiments.analyze results/qwen-local-smoke

The runner requires the live-run approval and positive ledger arguments for every non-stub model, even
on localhost. The zero configured token prices are an assumption for self-hosting, not a billing check or
a measure of compute cost; do not reuse them for paid services. Verify the endpoint and pricing before
running. Use a new output directory, record the exact model and quantization, and treat this small run as
a smoke test, not a model comparison. `--max-attempts 1` is not the default feedback protocol; parse
failures can still trigger a retry. The parser requires the prescribed JSON and Python fenced blocks.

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
