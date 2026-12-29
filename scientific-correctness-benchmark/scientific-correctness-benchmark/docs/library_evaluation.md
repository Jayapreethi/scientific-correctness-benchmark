# Computational library evaluation

This separate exploratory workflow evaluates Fisher-KPP solver implementations, not libraries in isolation.
It does not evaluate AI model detection or correction. The same candidate interface, frozen feedback and
held-out checks, grid sizes, initial conditions, and spectral oracle are used for each implementation.

## Current coverage

| Library | Implementation | Status |
| --- | --- | --- |
| NumPy | Existing forward Euler finite-difference reference | Implemented and sandboxed |
| SciPy | RK45 method of lines with finite differences | Implemented and sandboxed |
| JAX | Not implemented | Pending |
| PETSc / petsc4py | Not implemented | Pending |
| NVIDIA PhysicsNeMo | Not implemented | Pending |

PhysicsNeMo requires a trained or supplied model, explicit training provenance and reproducibility controls;
it is not equivalent to selecting a conventional numerical integrator. PETSc and JAX require separate
dependency and runtime validation for the spatial PDE solver. The separate uniform-case ML experiments below
test JAX and PhysicsNeMo models; they do not implement or test full spatial PDE solver integrations.

## Run

From the project directory, after installing the project and starting Docker Desktop:

```powershell
docker build -t scientific-correctness-benchmark:audit-candidate candidate-sandbox
docker build -f candidate-sandbox/Dockerfile.scipy -t scientific-correctness-benchmark:library-scipy candidate-sandbox
python -m experiments.evaluate_libraries
```

The command writes JSON to standard output only. Use a new file to preserve a report if desired. It records
the image ID, threshold and source hashes, host versions, individual check results, RMS oracle errors, and
observed convergence orders. Both candidates execute in the same isolated image with NumPy 2.5.5 and
SciPy 1.18.1; the original benchmark sandbox image and thresholds are unchanged. The sandbox is CPU-only.
Execution failures abort the report rather than being classified as scientific failures.

## Initial observation

On 2026-12-24 the NumPy reference passed all ten frozen checks. The SciPy implementation passed nine of
ten and failed `stability_probe`: its final perturbation divided by 1e-6 was approximately 0.00192,
compared with the frozen reference-calibrated threshold of 0.0000401. The perturbation decayed on this
case, but that is not proof of stability; the threshold violation is not proof of a SciPy defect. The SciPy
implementation's RMS errors versus the oracle on nx=60, 120, and 240 were approximately 0.006969,
0.001796, and 0.000453, with observed orders 1.96 and 1.99. The implementation uses RK45 tolerances
rtol=1e-8 and atol=1e-10; results may change with numerical settings.

The oracle also uses SciPy, although a different spatial representation and integrator; comparisons are
not fully independent at the library level. Exact heat and logistic checks provide additional evidence.
The original thresholds were calibrated to the NumPy reference, not this solver. These results do not
establish a library ranking, general correctness, performance, or general false-positive rates.

## Scientific ML smoke experiment

`experiments/evaluate_ml_libraries.py` evaluates trained regression models from scikit-learn, TensorFlow,
and AutoKeras on the spatially uniform Fisher-KPP case, where diffusion vanishes and the exact solution is
logistic growth with r=1. It is separate from the PDE solver workflow above and does not run the ten frozen
PDE checks. Dataset seed 42 produces 256 development inputs and 128 disjoint held-out inputs, each consisting
of an initial value and time; labels are computed analytically. The first 200 development inputs are used
for fitting and for calculating one shared input mean and standard deviation; the remaining 56 are reserved
for AutoKeras validation. Scikit-learn also performs its own early-stopping split, and TensorFlow does not
use the 56 validation examples. All three receive externally standardized inputs; AutoKeras's optional
normalization is disabled. TensorFlow and AutoKeras use float32, scikit-learn uses float64. Diagnostics are
held-out RMS and maximum absolute error, count and maximum excursion outside [0, 1], maximum initial-condition
error, and RMS logistic residual estimated with a central time difference of 0.001. Raw held-out outputs are
recorded without clipping. These finite samples do not establish correctness or prove bounds.

Build the separate CPU image and run each backend from the project directory in PowerShell:

```powershell
docker build -f candidate-sandbox/Dockerfile.ml -t scientific-correctness-benchmark:ml-cpu candidate-sandbox
docker run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges --pids-limit 128 --cpus 2 --memory 3g --tmpfs /tmp:rw,nosuid,size=512m --mount "type=bind,src=$PWD/experiments/evaluate_ml_libraries.py,dst=/work/evaluate_ml_libraries.py,readonly" scientific-correctness-benchmark:ml-cpu python /work/evaluate_ml_libraries.py sklearn
```

Run the same command with `tensorflow` and `autokeras` in place of `sklearn`. Add `--seed 41` to select a
model seed; dataset seed remains 42. The command emits JSON including the held-out features, targets,
unclipped model and baseline predictions, model seed and scaling parameters. To preserve output directly,
mount a dedicated writable output directory and pass `--output /results/<new-name>.json`; existing files are
never overwritten. The image pins NumPy 2.1.3,
scikit-learn 1.6.1, TensorFlow CPU 2.19.1, and AutoKeras 3.0.0. The Docker image ID identifies the resolved
transitive dependencies; the base image and those transitive dependencies are not locked. The scikit-learn
model uses early stopping and a maximum of 500 iterations; the TensorFlow model uses 300 full-batch updates;
AutoKeras uses one search trial with 10 epochs and the explicit 56-example validation set.
These are different models and unequal training budgets, so their results are not a fair library ranking.

The earlier single-seed table used inconsistent scaling and has been withdrawn; do not cite or compare its
numbers. On 2026-12-24 an exploratory CPU rerun with common external scaling and model seeds 41, 42, and 43
produced the following ranges (all on the same held-out examples):

Image ID: `sha256:67226a785d35eada8fff18db615bcf44634513edec24d0165d587e301fcbf70c`.

| Backend | Held-out RMS range | Outside [0, 1] / 128 | Maximum excursion range |
| --- | ---: | ---: | ---: |
| scikit-learn | 0.0214-0.0266 | 3-5 | 0.0225-0.0403 |
| TensorFlow | 0.0288-0.0367 | 5-8 | 0.0186-0.0414 |
| AutoKeras | 0.1781-0.2326 | 8-19 | 0.2195-0.5130 |

The training-mean baseline RMS was 0.2422 and returning the initial value had RMS 0.2737. Each tested model
beat both baselines, but AutoKeras was close to the mean baseline for seed 42 and may be undertrained. The
three runs per backend are not enough to establish a general rate or ranking. Original JSON reports are local
under `results/ml-logistic-review-20261224/` and contain the raw held-out predictions and baseline outputs.

AutoKeras emitted input-structure and optimizer-variable restoration warnings. For each of the three runs,
predictions captured from the in-memory best search epoch matched the exported search checkpoint exactly on
the 128 held-out inputs. This does not verify optimizer state or resumed training, nor does it test the separate
final-fit model. These results describe only these fitted models, settings, and samples; they do not characterize
the libraries generally or test spatial diffusion. Do not cite these exploratory numbers as benchmark results.

## Matched numerical-stack experiment

`experiments/compare_ml_stacks.py` is a separate exploratory uniform logistic experiment. JAX float32,
JAX float64, PyTorch float32, and PhysicsNeMo's `FullyConnected` model use the same 2-32-32-1 tanh network,
training and held-out examples, externally standardized inputs, 300 full-batch Adam updates at learning rate
0.001, and explicitly shared NumPy-generated initial weights for each seed. The code checks each framework's
initial forward pass against NumPy and records the initial parameter hash. All raw predictions, baselines,
data, scaling, versions, source hashes and settings are included in each JSON report. The output is not clipped.

PhysicsNeMo is evaluated in a paired comparison: data-only loss versus the same model and initialization
with an additional **custom PyTorch-autograd** mean-squared logistic residual penalty of weight 1 on the
200 supervised training inputs. The derivative accounts for time-input scaling; an exact logistic solution
was checked to have residual below 1e-12 in float64. This is not a PhysicsNeMo built-in PDE solver, and it
does not test spatial diffusion. The PhysicsNeMo and PyTorch images use different PyTorch and NumPy versions.

Build the two CPU images, with Docker running, from the project directory:

```powershell
docker build -f candidate-sandbox/Dockerfile.ml-stacks -t scientific-correctness-benchmark:ml-stacks-cpu candidate-sandbox
docker build -f candidate-sandbox/Dockerfile.physicsnemo -t scientific-correctness-benchmark:physicsnemo-cpu candidate-sandbox
docker run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges --pids-limit 256 --cpus 2 --memory 3g --tmpfs /tmp:rw,nosuid,size=512m --mount "type=bind,src=$PWD/experiments,dst=/work/experiments,readonly" scientific-correctness-benchmark:ml-stacks-cpu python -m experiments.compare_ml_stacks jax32 --seed 41
```

Use `jax64` or `torch` for the other matched-stack cases. Use the PhysicsNeMo image with
`physicsnemo_data` or `physicsnemo_physics` for the paired cases. To preserve JSON directly, mount a writable
results directory and add `--output /results/<new-name>.json`; existing files are not overwritten. The
PhysicsNeMo image runs on CPU and warns that CUDA is unavailable, as expected. Images are not fully locked
for transitive dependencies; record their image IDs. The runs below used JAX 0.5.3, PyTorch 2.6.0+cpu for
the stack comparison, and PhysicsNeMo 2.3.0 with PyTorch 2.13.0+cpu. The respective image IDs were
`sha256:1c9c0188e8f24c9906d6ca2fc8b1f148d7f708bfada7577f2dd805df971e007b` and
`sha256:f5650908c4c45f521ea11b478d9ab217ea71e11fe0361bb47ced84038b8f5f58`.

On 2026-12-24 the three fixed model seeds 41, 42, and 43 yielded the following exploratory PhysicsNeMo
results on the same 128 held-out samples. RMS residual uses finite differences, separately from the training
penalty. Bounds are counted on raw outputs, with no numerical tolerance or clipping.

| Seed | Data-only RMS | Physics-loss RMS | Data-only residual RMS | Physics-loss residual RMS | Data-only outside [0,1] | Physics-loss outside [0,1] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 41 | 0.04262 | 0.05545 | 0.05090 | 0.04336 | 11 | 7 |
| 42 | 0.01693 | 0.02412 | 0.02700 | 0.01715 | 0 | 0 |
| 43 | 0.03141 | 0.03623 | 0.04281 | 0.02877 | 2 | 0 |

Across these seeds, the maximum difference in held-out predictions between JAX float32 and float64 was
9.1e-7, and between JAX float32 and PyTorch float32 was 7.7e-7. The custom residual penalty reduced the
measured residual in each pair and reduced or preserved the count of out-of-range values, while increasing
held-out RMS error in each pair. The small fixed dataset, single loss weight, short training and three seeds
cannot establish general benefits, statistical significance, a library ranking, or PDE validity. The 15
local JSON reports are in `results/ml-stack-provenance-20261224/`; they are not published benchmark results.

## Spatial Fisher-KPP exploration

`experiments/spatial_ml.py` extends the matched network to a nonuniform spatial trajectory. The problem is
`u_t = 0.5 u_xx + u(1-u)` on `[0, 10]` with no-flux boundaries, `T=2`, and initial condition
`0.4 + 0.2 cos(pi x / 10)`. The existing spectral oracle generates values on 81 spatial nodes and 41 time
points. A fixed seed selects 256 of 3,321 grid points for supervised training; the other 3,065 points are
held out from the supervised loss. This is interpolation on one trajectory, not generalization to unseen
initial profiles, parameters, meshes, or times outside the sampled grid. The split is random across one
trajectory, not an independently generated test trajectory.

JAX float32/float64, PyTorch, and the two PhysicsNeMo modes use the same tanh network, per-seed initial
weights, 300 full-batch Adam updates, and deterministic coordinate scaling. PhysicsNeMo's additional custom
PyTorch-autograd loss uses the PDE residual at the 256 supervised coordinates and the no-flux derivative at
both boundaries at all 41 grid times, each with weight 1. Boundary coordinates may coincide with held-out
locations, but their oracle solution values are not used in that penalty. The data-only mode has neither
constraint penalty. This is not a PhysicsNeMo built-in PDE solver. The CPU container images and versions are
the same as in the matched numerical-stack experiment. Training differences between JAX and PyTorch Adam
implementations and different image dependencies limit claims of exact numerical equivalence.

Held-out solution errors exclude supervised points. The finite-difference PDE residual, no-flux boundary
gradient, mass-balance defect, initial-condition error, and bound violations are measured across the full
grid and can include training or collocation points; they are not independent held-out physics tests. No
threshold was calibrated for this experiment, and these checks are not the ten frozen solver checks.

For three seeds, the PhysicsNeMo data-only and PDE-plus-boundary penalty runs yielded:

| Seed | Data RMS | Physics RMS | Data PDE residual RMS | Physics PDE residual RMS | Data boundary max | Physics boundary max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 41 | 0.01530 | 0.01979 | 0.02337 | 0.01382 | 0.05272 | 0.04683 |
| 42 | 0.01676 | 0.02003 | 0.02233 | 0.02108 | 0.05599 | 0.04373 |
| 43 | 0.01620 | 0.01671 | 0.01985 | 0.01076 | 0.05550 | 0.04578 |

The penalty also reduced the measured maximum mass-balance defect per unit length in each pair
(0.04956 to 0.02393, 0.03959 to 0.01403, and 0.03991 to 0.01383). No grid predictions were outside
`[0, 1]` in any of the 15 spatial runs. The oracle itself has a nonzero finite-grid residual of about
0.000034 and maximum boundary gradient of about 0.0000036 under these diagnostics. On the same held-out
points, the training-mean and unchanged-initial-profile baselines have RMS errors 0.17809 and 0.25192.
The maximum prediction difference between JAX float32 and float64 was 4.2e-7 across the three seeds;
the maximum difference between JAX float32 and PyTorch float32 was 4.8e-7.

These are exploratory observations about a small, single-trajectory experiment, not evidence that a library
or model is generally correct, a library ranking, or a statistical comparison. Physics penalties can improve
some measured constraints while worsening interpolation accuracy. No GPU run was performed.

To reproduce, build the two CPU images as above. From the project directory, create a **new** results
directory and dataset (the command refuses to overwrite an existing file):

```powershell
python -m experiments.spatial_ml dataset --output results/spatial-new/dataset.json
docker run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges --pids-limit 256 --cpus 2 --memory 3g --tmpfs /tmp:rw,nosuid,size=512m --mount "type=bind,src=$PWD/experiments,dst=/work/experiments,readonly" --mount "type=bind,src=$PWD/results/spatial-new,dst=/results" scientific-correctness-benchmark:physicsnemo-cpu python -m experiments.spatial_ml physicsnemo_physics --seed 41 --dataset /results/dataset.json --output /results/physicsnemo_physics-41.json
```

Create the `results/spatial-new` directory before generating the dataset. Use `physicsnemo_data` with
the same image or `jax32`, `jax64`, and `torch` with the `ml-stacks-cpu` image. Seed values 41-43 were
used above. Reports and the shared dataset are local under `results/spatial-ml-review-20261224/`; each
report includes the dataset hash, source hashes, initial-weight hash, version, settings, and raw grid outputs.
The dataset is produced by the host SciPy spectral oracle, not the candidate container.

## Conventional-test follow-up

An earlier combined run failed `test_all_variants_pass_conventional_tests` without identifying the variant.
On 2026-12-24, the same test passed on a clean detached checkout of baseline commit `5f2dd98` and also passed
on this branch. The earlier failure remains unexplained; neither rerun establishes its cause or shows that the
entire suite passes. No changes were made to the original benchmark's thresholds or candidate image.