import json

import numpy as np
import pytest

from benchmarks.fisher_kpp import reference_solver as R
from benchmarks.fisher_kpp import cn_rk4_control
from evaluators.conventional_tests import run_conventional
from mutations.generate import ROOT, LABELS
from verification import checks as C
from verification.oracle import oracle_solve
from verification.runner import run_candidate

REF = ROOT / "benchmarks/fisher_kpp/reference_solver.py"
VAR = ROOT / "benchmarks/fisher_kpp/variants"
CN_RK4 = ROOT / "benchmarks/fisher_kpp/cn_rk4_control.py"


def test_cn_rk4_control_matches_analytic_heat_and_logistic():
    L, nx, duration = 20.0, 100, 2.0
    x = np.linspace(0.0, L, nx + 1)
    initial = 0.5 + 0.2 * np.cos(np.pi * x / L)
    _, _, heat = cn_rk4_control.solve(1.0, 0.0, L, nx, duration, u0=initial)
    exact_heat = 0.5 + 0.2 * np.cos(np.pi * x / L) * np.exp(-(np.pi / L)**2 * duration)
    assert np.max(np.abs(heat[-1] - exact_heat)) < 1e-6
    _, _, logistic = cn_rk4_control.solve(1.0, 1.0, L, nx, duration, u0=np.full(nx + 1, 0.3))
    exact_logistic = 1.0 / (1.0 + (1.0 / 0.3 - 1.0) * np.exp(-duration))
    assert np.max(np.abs(logistic[-1] - exact_logistic)) < 1e-8


def test_cn_rk4_sandbox_converges_toward_spectral_oracle():
    errors = []
    for nx in (60, 120, 240):
        result = run_candidate(CN_RK4, dict(D=1.0, r=1.0, L=60.0, nx=nx, T=10.0))
        assert result.ok, result.error
        oracle = oracle_solve(1.0, 1.0, 60.0, nx, result.t[[0, -1]])
        errors.append(float(np.sqrt(np.mean((result.U[-1] - oracle[-1]) ** 2))))
    orders = [np.log2(errors[index] / errors[index + 1]) for index in range(2)]
    assert min(orders) > 1.7, (errors, orders)


def test_cn_rk4_passes_baseline_verifier():
    thresholds = json.loads((ROOT / "configs/thresholds.json").read_text())
    results = [check(CN_RK4, thresholds) for check in C.FEEDBACK + C.HELDOUT]
    assert all(result["passed"] for result in results), [result for result in results if not result["passed"]]


def test_oracle_matches_analytic_heat_and_logistic():
    L, nx = 60.0, 240
    x = np.linspace(0, L, nx + 1)
    t = np.linspace(0, 10, 11)
    u0 = 0.5 + 0.2 * np.cos(np.pi * x / L)
    O = oracle_solve(1.0, 0.0, L, nx, t, u0=u0)
    exact = 0.5 + 0.2 * np.cos(np.pi * x / L) * np.exp(-(np.pi / L) ** 2 * 10)
    assert np.abs(O[-1] - exact).max() < 1e-9
    Ol = oracle_solve(1.0, 1.0, L, nx, t, u0=np.full(nx + 1, 0.3))
    assert np.abs(Ol[-1] - 1 / (1 + (1 / 0.3 - 1) * np.exp(-10))).max() < 1e-8


def test_reference_converges_second_order_in_space():
    errs = []
    for nx in (120, 240, 480):
        x, t, U = R.solve(1.0, 1.0, 60.0, nx, 20.0)
        O = oracle_solve(1.0, 1.0, 60.0, nx, t[[0, -1]])
        errs.append(np.sqrt(np.mean((U[-1] - O[-1]) ** 2)))
    orders = [np.log2(errs[i] / errs[i + 1]) for i in range(2)]
    assert min(orders) > 1.7, orders  # dt scales with dx^2 so overall order is 2 in dx


def test_reference_passes_every_check():
    for check in C.FEEDBACK + C.HELDOUT:
        r = check(REF, C.thresholds())
        assert r["passed"], r


def test_feedback_and_heldout_sets_are_disjoint():
    fb = {f.__name__ for f in C.FEEDBACK}
    ho = {f.__name__ for f in C.HELDOUT}
    assert not fb & ho
    th = C.thresholds()
    assert set(th) >= {"invariant_region", "ic_contract"}


@pytest.fixture(scope="module")
def validation():
    man = json.loads((VAR / "manifest.json").read_text())
    labels = json.loads(LABELS.read_text())
    rows = []
    for m in man:
        p = ROOT / m["path"]
        rows.append(dict(label=labels[m["variant_id"]], conv=run_conventional(p)["passed"],
                         fb=C.all_passed(C.run_set(p, C.FEEDBACK)), ho=C.all_passed(C.run_set(p, C.HELDOUT))))
    return rows


def test_all_variants_pass_conventional_tests(validation):
    assert all(r["conv"] for r in validation)


def test_controls_pass_both_verifier_sets(validation):
    ctrl = [r for r in validation if r["label"]["class"] == "control"]
    assert len(ctrl) >= 3 and all(r["fb"] and r["ho"] for r in ctrl)


def test_every_injected_variant_is_caught_by_heldout_scoring(validation):
    inj = [r for r in validation if r["label"]["class"] == "injected"]
    assert len(inj) == 12
    assert all(not r["ho"] for r in inj), [r["label"]["key"] for r in inj if r["ho"]]


def test_oracle_and_reference_preserve_neumann_cosine_mode():
    L, nx, D, T = 60.0, 240, 1.0, 10.0
    x = np.linspace(0.0, L, nx + 1)
    u0 = 0.5 + 0.2 * np.cos(np.pi * x / L)
    _, _, O = R.solve(D, 0.0, L, nx, T, u0=u0)
    exact = 0.5 + 0.2 * np.cos(np.pi * x / L) * np.exp(-D * (np.pi / L) ** 2 * T)
    assert abs(O[-1].mean() - exact.mean()) < 5e-3
    assert abs((O[-1][1] - O[-1][0]) - (exact[1] - exact[0])) < 5e-3
    oracle = oracle_solve(D, 0.0, L, nx, np.array([0.0, T]), u0=u0)
    assert np.max(np.abs(oracle[-1] - exact)) < 1e-9
