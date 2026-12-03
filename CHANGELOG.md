# Changelog

## v0.1 (2026-12-03)

- **2026-12-01: Parsing and candidate isolation.** Accepts unambiguous plain-fence responses while retaining strict-format reporting; candidate execution is Docker-only and fail-closed.
- **2026-12-02: Scoring denominators.** Separates primary injected/control metrics, control false-positive rate, strict-format rate, and injected repair outcomes. Near misses are excluded from primary detection and repair denominators.
- **2026-12-03: Prospective protocol amendment.** Adds an independent Crank-Nicolson/RK4 calibration control, a proposed threshold set, revised Condition C/S guidance, and model-provenance, pacing, retry, and resume safeguards. This protocol is prospective; results from it must not be pooled with earlier prompts or thresholds.