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

## Natural error experiment
experiments/natural_errors.py asks a model to write the solver from a specification, screens it, and marks
modules that pass conventional tests but fail a verifier as candidates only.
