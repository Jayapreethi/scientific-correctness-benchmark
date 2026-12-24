from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.fisher_kpp import scipy_ivp
from experiments import evaluate_libraries


def test_scipy_solver_matches_analytic_heat_and_logistic():
    length, nx, duration = 20.0, 100, 2.0
    x = np.linspace(0.0, length, nx + 1)
    initial = 0.5 + 0.2 * np.cos(np.pi * x / length)
    _, _, heat = scipy_ivp.solve(1.0, 0.0, length, nx, duration, u0=initial)
    exact_heat = 0.5 + 0.2 * np.cos(np.pi * x / length) * np.exp(-(np.pi / length) ** 2 * duration)
    assert np.max(np.abs(heat[-1] - exact_heat)) < 1e-6
    _, _, logistic = scipy_ivp.solve(1.0, 1.0, length, nx, duration, u0=np.full(nx + 1, 0.3))
    exact_logistic = 1.0 / (1.0 + (1.0 / 0.3 - 1.0) * np.exp(-duration))
    assert np.max(np.abs(logistic[-1] - exact_logistic)) < 1e-8


def test_scipy_solver_supports_source_without_modifying_initial_state():
    initial = np.full(21, 0.1)
    _, _, solution = scipy_ivp.solve(1.0, 0.0, 20.0, 20, 1.0, u0=initial,
                                    source=lambda x, time: np.ones_like(x))
    assert np.allclose(initial, 0.1)
    assert np.allclose(solution[-1], 1.1, atol=1e-8)


def test_library_evaluation_reports_refinement_and_checks(monkeypatch, tmp_path):
    candidate = tmp_path / "candidate.py"
    candidate.write_text("pass", encoding="utf-8")
    check_result = {"check": "test", "passed": True, "detail": "ok"}
    monkeypatch.setattr(evaluate_libraries.checks, "run_set", lambda path, group: [check_result])
    monkeypatch.setattr(evaluate_libraries, "oracle_solve", lambda D, r, L, nx, time: np.zeros((2, nx + 1)))
    monkeypatch.setattr(evaluate_libraries.runner, "run_candidate", lambda path, config: SimpleNamespace(
        ok=True, t=np.array([0.0, 10.0]), U=np.full((2, config["nx"] + 1), 1.0 / config["nx"] ** 2)))

    report = evaluate_libraries.evaluate(candidate)

    assert report["feedback"] == [check_result]
    assert report["heldout"] == [check_result]
    assert report["refinement"]["nx"] == [60, 120, 240]
    assert np.allclose(report["refinement"]["observed_orders"], [2.0, 2.0])


def test_library_evaluation_does_not_count_sandbox_failure_as_scientific_failure(monkeypatch, tmp_path):
    candidate = tmp_path / "candidate.py"
    candidate.write_text("pass", encoding="utf-8")
    monkeypatch.setattr(evaluate_libraries.checks, "run_set", lambda path, group: [
        {"check": "test", "passed": False, "detail": "execution failed: sandbox unavailable"}
    ])

    with pytest.raises(RuntimeError, match="sandbox unavailable"):
        evaluate_libraries.evaluate(candidate)