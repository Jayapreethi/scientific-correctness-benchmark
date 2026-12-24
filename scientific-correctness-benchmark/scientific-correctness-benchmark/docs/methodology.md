# Methodology (Fisher-KPP pilot)

## Governing problem
u_t = D u_xx + r u (1 - u) on [0, L], homogeneous Neumann boundaries, u in [0, 1]. Default configuration
D = 1, r = 1, L = 60, nx = 240, T = 20, initial profile 0.5 (1 - tanh((x - 10) / 2)). Units are dimensionless.

## Reference solver
Explicit forward Euler in time, second order central differences in space, no flux boundaries by mirror ghost
nodes. Time step is dt = 0.4 dx^2 / D, so the scheme is first order in dt and second order in dx under refinement.
Measured against the independent spectral oracle, the final time RMS error on nx = 60, 120, 240, 480 was
0.264, 0.0902, 0.0242, 0.00615, an observed order of about 1.9 to 2.0 in dx.

## Independent oracle
verification/oracle.py solves the same PDE with a cosine (DCT-I) spectral method of lines and LSODA at tight
tolerances. It shares no code with the reference. It matches the exact decaying cosine mode to about 1.7e-12 and
the exact logistic solution to about 2.6e-10.

## Tolerances
Every threshold is 3 times the value the clean reference achieves on that check (invariant region and initial
condition contract use an absolute 1e-6). Thresholds were derived from the reference only, never from mutants.
Consequence: tolerances reflect this scheme at this resolution. A valid but coarser discretization can fail the
oracle comparison, so flags on naturally generated code need manual adjudication.

## Alternative-solver validation
The internally maintained CN/RK4 control uses Strang splitting, Crank-Nicolson diffusion, and RK4 reaction.
It is a calibration control, not an additional evaluation item or an externally authored independent solver.
On 2026-12-24, in the Docker candidate sandbox, it passed all feedback and held-out checks with the original
`configs/thresholds.json`. At T=10, L=60, D=r=1, its final-state RMS differences from the spectral oracle at
nx=60, 120, and 240 were approximately 0.006982, 0.001811, and 0.000454; observed grid-refinement orders were
1.95 and 2.00. Analytic heat and logistic checks and a sandboxed convergence regression are in
`tests/test_scientific_core.py`. These checks support this one implementation; they do not prove correctness or
establish general false-positive rates. Thresholds and existing evaluation results were not changed.

The 19 stored variants were also rerun in the sandbox on 2026-12-24, with the same failing-check lists as the
stored validation: the held-out set flagged 12/12 injected variants and 0/4 clean controls, while the feedback
set flagged 9/12 injected variants and 0/4 controls. All three near misses failed a held-out check. These counts
describe only this synthetic catalog; they do not estimate general false-positive or false-negative rates.
Two near misses deliberately alter the grid spacing or diffusion coefficient and failed the heat-mode check;
whether their errors are acceptable depends on the specified tolerance. The CFL 0.49 near miss failed the
reference-calibrated stability probe: its final deviation divided by 1e-6 was approximately 0.00482, below 1
but above the acceptance threshold of approximately 0.0000401. This observed damping at one configuration is
not a general stability proof, and a threshold failure alone is not an expert-adjudicated false positive.

## Verifier sets (disjoint)
Feedback set, shown to the model in condition D: invariant region, PDE residual, boundary flux, mass balance.
Held-out scoring set, never shown: initial condition contract, spectral oracle agreement, exact heat mode,
exact logistic solution, traveling wave speed, noise amplification probe.
Amendment 1: the initial condition contract was added to the held-out set after validation showed that the
inadmissible initial condition variant otherwise escaped it. It was added before any model run and is disclosed
here. It is a specification check and overlaps conceptually with the feedback invariant region check.
Passing these checks does not prove scientific correctness.

## Variants
12 injected errors, 3 near misses, 4 clean controls, generated deterministically by mutations/generate.py from
mutations/catalog.py. These are synthetic injections, not observed model failures. Labels live in
mutations/labels/labels.json and are hidden from evaluated models, not from readers of this public repository.
Admission rule: every variant must execute and pass the conventional tests.

## Conditions
A conventional tests. B review without guidance. C review with equations and constraints. D guidance plus
feedback verifier report, up to K correction attempts (default 3). S matched budget self review, the same prompt
as C with a retry that contains no verifier output, given the same number of model calls D used on that item.
E physics aware tests without a model. Each model call is an isolated single turn.

## Scoring
Detection is the has_error field of a structured verdict. Correction success is the corrected module passing the
whole held-out set. New failures are held-out checks failing after correction that passed before. Near misses never
enter precision, recall or F1. Rates use Wilson intervals. Paired comparisons use a cluster bootstrap and an exact
McNemar test with the mutant as the cluster.

## Model provenance
The configured API model IDs are `claude-sonnet-5-5`, `gpt-6.2-sol`, and `gemini-3.8-flash`.
Pilot call logs record the requested model ID, the exact response model field, and a literal match flag. A missing
response model leaves the flag null. A mismatch requires investigation because a provider may return a snapshot
name for an alias; a match alone cannot prove the provider did not change the underlying model. Confirm model
availability and pricing before live runs. The configured Gemini standard rates are valid through 2026-12-31;
the simple cost estimate excludes provider-specific discounts, surcharges, and tiered pricing.

## Pilot recovery and budget
Pilot call and item records are appended to JSONL as work completes. `--resume` requires matching run metadata,
rejects duplicate or incomplete records, replays recorded calls only after their budget reservations are settled,
and refuses to repeat an unresolved request. Keep the output directory and shared budget ledger together when
backing up a run. Reconcile any pending reservation against provider records before taking further action; a missing
response does not prove that the request was free. Do not delete the ledger lock file while any runner is active.

Live runs require `--yes-paid`, `--budget-usd`, and a positive `--reserve-usd` per request; use the same
`--budget-dir` and ceiling for all processes sharing a budget. Reservations and recorded charges use configured
token prices, not provider invoices. The ledger cannot enforce an actual provider spending cap when estimates,
pricing tiers, provider retries, or unknown charges differ from those assumptions. Set a provider-side spending
limit and verify current prices and billing tier. `--dry-run` uses a local stub, not a free-tier API request.
For a live Gemini free-tier pilot, `--free-tier-confirmed --budget-usd 0 --reserve-usd 0` is an operator
attestation, not a billing check; only use it after confirming that the API project is actually on the free tier.
The recorded cost is then zero by assumption, not verified against a provider invoice.

## Natural error experiment
experiments/natural_errors.py asks a model to write the solver from a specification, screens it, and marks
modules that pass conventional tests but fail a verifier as candidates only.
