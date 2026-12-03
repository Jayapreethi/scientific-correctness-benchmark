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

# Scoring denominator amendment

Date: 2026-12-02

## Motivation

Review of the provider-orchestration summary found that detection, classification, strict-format, and repair rates used a shared denominator. That mixed controls and near misses into measures intended to describe injected-error detection and correction, and treated parse validity inconsistently with strict-format compliance.

## Revised summary definitions

- `n_valid` counts every response that can be parsed, including near misses.
- Detection and classification accuracy use parse-valid injected variants and controls; near misses are excluded from these primary metrics.
- `false_positive_rate_controls` uses parse-valid controls only.
- `strict_format_rate` uses all parse-valid responses, including near misses. A response can be semantically parsed without satisfying the required strict format.
- `repair_success_injected` uses parse-valid injected variants only.
- `repair_success_given_detected` uses parse-valid injected variants that were detected as errors.
- Empty denominators produce `null` rather than a fabricated zero rate.

## Scope and provenance

This corrects summary calculations after the frozen baseline. It does not change benchmark labels, prompts, thresholds, verifier checks, raw responses, or candidate solver code. Existing summaries produced with the prior calculation must not be compared as if they used the revised definitions.

The pre-amendment orchestration summary is retained locally as `results/orchestration/manual-claude/report/summary.pre-scoring-amendment.json`. Prompts p0000 and p0001 were re-scored with the revised code and Docker sandbox. Their two-row report is isolated at `results/orchestration/manual-claude/report/scoring-amendment-rescore/`; the prior full-cohort summary was not overwritten. These orchestration reports are ignored by Git. No headline metrics are reported here.

## Review decisions

- Retain the frozen `analytic_heat` threshold of 3.199488307625842e-07, derived as three times the reference error. In the stored variant validation all four controls pass this check, but two near misses fail it. It is sensitive to small changes and is not a general test of solver correctness; changing it requires a separate prospective amendment, not tuning to these variants.
- The stored validation reports three of twelve injected variants passing all feedback checks, not four. The feedback checks do not flag those variants; this does not establish that condition D provides no benefit on them.
- Retain the existing keyword localization flag only as an unvalidated exploratory field. Substring matches can be generic or miss equivalent descriptions, and controls are automatically marked correct. Exclude it from headline metrics until an independently validated adjudication procedure is specified and applied.

## Validation

The focused orchestration tests pass (7 tests), and the full project suite passes (28 tests). The p0000/p0001 scoped re-score completed using the Docker candidate sandbox; its ignored report is retained locally for comparison, and the previous full-cohort summary remains unchanged.

# Prospective calibration and guidance amendment

Date: 2026-12-03

This amendment defines a prospective protocol, separate from the frozen baseline and prior model responses. The 19-item evaluation matrix remains unchanged; the independent calibration control is not a twentieth evaluation item.

The calibration control uses Crank-Nicolson diffusion with discrete no-flux boundary rows and RK4 reaction half-steps in a Strang splitting. The proposed `configs/thresholds.cn_rk4.json` keeps each original held-out limit or three times the control's measured error, whichever is larger; the initial-condition contract and all feedback limits are unchanged. Only the stability-probe limit increased, from 4.013323007256986e-05 to 4.619371551939366e-05. Both the reference and calibration control passed the six held-out checks against the proposed thresholds. A fresh Docker revalidation of all 19 existing variants found all four controls pass and all twelve injected variants fail at least one held-out check; all three near misses also fail at least one check. The original `configs/thresholds.json` remains unchanged.

Condition C and matched self-review S use revised guidance without explicit mass-balance or front-speed hints. Condition D retains its previous guidance and feedback. Generated manual prompt files are historical artifacts and are not rewritten; new pilot runs generate prompts from the revised templates. Results collected under different prompts or thresholds must not be pooled as though they used the same protocol.

The pilot runner can explicitly select a threshold file with `--thresholds` and records its SHA-256 and the Condition C guidance SHA-256 in run metadata. API model IDs, prices, spending limit, and publication destination must be settled before a paid evaluation. No new model results are claimed by this amendment.
