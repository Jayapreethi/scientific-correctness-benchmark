# Pre-pilot infrastructure amendment

Date: 2026-12-01

## Motivation

During the first manual p0000 evaluation, the persisted response contained plain JSON and Python fences rather than the parser's previously required `json` and `python` labels. The parser rejected the otherwise unambiguous response. This amendment improves infrastructure handling only.

## Changes

- `evaluators/parsing.py` accepts labeled fences and unambiguous ordered plain fences.
- Parsing validates the complete JSON schema and Python syntax without modifying Python source.
- Strict format compliance is reported separately from successful semantic extraction.
- `verification/runner.py` executes candidates only through Docker. Host execution is never used as a fallback.
- Docker runs use disabled networking, dropped capabilities, read-only root filesystems, resource limits, restricted temporary storage, and minimal candidate/output mounts.

## Provenance

The original p0000 persisted bytes must remain unchanged. The plain-fence provenance is uncertain because the browser response that established the original labeled form is not available byte-for-byte. The response SHA-256 is recorded separately.

## Scientific freeze

This amendment does not modify governing equations, reference solver, mutation definitions, thresholds, verifier criteria, experimental conditions, randomization seed, or correction budgets. Frozen baseline commit and tag remain authoritative.

# Candidate execution sandbox security amendment

## Scope

This amendment changes infrastructure only. It does not alter equations, reference or mutation code, prompts, labels, thresholds, verification logic, scoring methodology, or correction budgets.

## Candidate image

The candidate environment is built from `candidate-sandbox/Dockerfile` using only:

- the pinned candidate runtime dependency `numpy==2.5.5`;
- the isolated `candidate-sandbox/worker.py`;
- a candidate file bind-mounted at `/sandbox/candidate.py`; and
- a temporary output bind-mounted at `/sandbox/out`.

The repository's private `manual/`, `prompts/`, `mutations/`, `results/`, thresholds, reference implementations, and verification logic are not copied into the image.

## Trusted/evaluator separation

The trusted host or trusted evaluator container performs parsing, threshold loading, verification, and scoring. Candidate modules execute only inside the untrusted `scientific-correctness-benchmark:audit-candidate` container and communicate by JSON configuration plus the result NPZ only.

## Runtime isolation

Each candidate run uses disabled networking, a read-only root filesystem, an unprivileged UID, dropped Linux capabilities, `no-new-privileges`, process, CPU, and memory limits, and restricted temporary storage. No Docker socket or host repository mount is provided.

## Defense in depth

The repository-level and candidate-context `.dockerignore` files exclude private evaluation artifacts and repository internals from Docker build contexts. Tests assert that no private repository or socket mount is requested by the runner.

## Remaining limitation

A bind-mounted host candidate file is the only host-derived input visible to the candidate process. Candidate code can inspect the container's own `/sandbox` and standard libraries, but private benchmark artifacts are absent from the image and the container cannot reach the Docker daemon or host repository.
