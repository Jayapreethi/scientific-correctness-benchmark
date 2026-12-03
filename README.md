# Scientific Correctness Benchmark

![Uploading Green Path to Trustworthy Computing.png…]()


This repository is a research pilot for evaluating whether AI-generated scientific code is correct in more than the ordinary software sense. It asks whether a model can identify and repair errors that still produce code with the expected interface, shapes, and finite outputs.

![Code execution is not the same as scientific validity; trustworthy scientific computing also requires physical consistency, numerical stability, and reproducibility.](images/Green%20Path%20to%20Trustworthy%20Computing.png)

The pilot focuses on the one-dimensional Fisher-KPP equation,

\[
u_t = D u_{xx} + r u(1-u), \qquad u_x(0,t)=u_x(L,t)=0,
\]

and evaluates candidate solvers against numerical and physical checks. The benchmark is model-agnostic; provider integrations are separate from the scientific verification code.

## Current status

This is the v0.1 pilot harness; no reportable model results are available yet. The initial manual run produced four parse-valid responses in total (B=1, C=2, D=0, S=1), with the other 72 responses failing to parse. Results collected under different protocols, prompts, or threshold sets must not be pooled as if they were from one experiment. The variants are synthetic test cases, not observed model failures.

This repository publishes the mutation labels and verifier checks for transparency and reproducibility. It is therefore **not a blind benchmark**: evaluated models may have encountered the checks or labels during training or through prior access to this repository.

## What is evaluated

The variant set contains injected scientific errors, clean controls, and near-miss cases. All variants are designed to pass conventional software checks. Evaluation separates detection from correction:

- Detection: whether a structured verdict identifies an injected error.
- Correction: whether the revised solver passes the held-out checks without introducing new failures.
- Feedback comparison: whether physics-based verifier feedback helps beyond a matched self-review budget.
- Natural-error screening: whether model-written solvers pass conventional checks but fail a scientific verifier. These are candidates for review, not automatically counted as confirmed errors.

The checks cover the invariant range, PDE residual, no-flux boundary behavior, mass balance, agreement with an independent spectral oracle, analytic heat and logistic solutions, traveling-wave speed, and a stability probe. Passing a finite set of checks does not prove correctness.

## Repository layout

The Python project is in `scientific-correctness-benchmark/scientific-correctness-benchmark/`.

- `benchmarks/`: reference solver and generated variants.
- `verification/`: candidate runner, physics checks, calibration, and spectral oracle.
- `evaluators/`: response parsing and scoring.
- `experiments/`: pilot runs, analysis, and provider orchestration.
- `mutations/`: injected variant generation and published labels.
- `prompts/`: evaluation prompt templates.
- `docs/`: methodology, research questions, and limitations.

## Setup and validation

Requirements: Python 3.11 or newer and Docker with its daemon running. Candidate code is executed in a Docker container; the verifier intentionally does not fall back to running candidate code on the host. On Windows, use WSL2 with Docker. The Windows setup guide notes that native Windows has not been validated.

From the repository root, build the candidate sandbox image:

```sh
docker build -t scientific-correctness-benchmark:audit-candidate \
  scientific-correctness-benchmark/scientific-correctness-benchmark/candidate-sandbox
```

Then install and test the Python project:

```sh
cd scientific-correctness-benchmark/scientific-correctness-benchmark
python -m venv .venv
# Activate the environment, then:
python -m pip install -e ".[dev]"
python -m pytest -q
python -m experiments.validate_variants
```

Run the stub-model dry run with no provider API calls or model charges:

```sh
python -m experiments.run_pilot --model stub --dry-run --reps 1 --out results/dryrun
python -m experiments.analyze results/dryrun
```

Generated outputs are written under `results/`, which is excluded from Git. Re-run generation or calibration only when intentionally changing the benchmark; see the [evaluation protocol](scientific-correctness-benchmark/scientific-correctness-benchmark/EVALUATION_PROTOCOL.md) and [methodology](scientific-correctness-benchmark/scientific-correctness-benchmark/docs/methodology.md).

## Running model evaluations

Live provider calls can incur charges. Set the provider credentials in your environment, install the provider extra, and configure the exact model ID and current prices in `configs/models.yaml`. Do not put credentials in configuration files or commit them.

The legacy pilot runner requires an explicit paid-run flag:

```sh
python -m pip install -e ".[anthropic]"
python -m experiments.run_pilot --model claude --reps 1 --limit 3 \
  --yes-paid --out results/claude_smoke
```

Provider orchestration is available through `python -m experiments.orchestrator`. Live orchestration requires both `--live` and `--approve-live`, plus positive request and cost limits. The orchestration workflow also expects a local prompt manifest at `manual/key.json`; that private file is intentionally not included in this repository. Read the [orchestration guide](scientific-correctness-benchmark/scientific-correctness-benchmark/README.md) before using it. Mock-provider output is for testing only and must not be reported as model data.

## Data handling and limitations

API keys, the manual prompt manifest, raw manual responses, and collected result directories are excluded by the ignore rules. Check `git status` before publishing collected data, and never commit credentials or private evaluation material.

The verifier thresholds are calibrated to the reference solver and this grid resolution; a valid but coarser method can be flagged. The feedback and held-out checks are disjoint in implementation, but share the problem definition and were written by the same author. The benchmark covers one domain and a small set of synthetic mutations, and its public checks may have appeared in model training data.

See [limitations](scientific-correctness-benchmark/scientific-correctness-benchmark/docs/limitations.md) for the full discussion.

## Citation and license

The project is released under the [MIT License](LICENSE). Citation metadata is provided in [CITATION.cff](CITATION.cff).
