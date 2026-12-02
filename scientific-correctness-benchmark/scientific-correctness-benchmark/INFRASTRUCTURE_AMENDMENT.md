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
