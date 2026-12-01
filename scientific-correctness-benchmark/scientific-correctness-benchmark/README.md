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
