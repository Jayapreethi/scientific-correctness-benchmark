"""Physics checks for Fisher-KPP. Two disjoint sets share no check implementation.

FEEDBACK set (shown to a model in condition D): residual style checks on the candidate's own output.
HELD-OUT set (scoring only, never shown): comparisons against independent solutions
(spectral oracle, analytic heat mode, analytic logistic, traveling wave speed).
Thresholds live in configs/thresholds.json and are derived from the clean reference, not from mutants.
"""
import json
import pathlib

import numpy as np

from verification.oracle import oracle_solve
from verification.runner import run_candidate

ROOT = pathlib.Path(__file__).resolve().parent.parent
THRESH_PATH = ROOT / "configs/thresholds.json"
MAIN = dict(D=1.0, r=1.0, L=60.0, nx=240, T=20.0)


def thresholds():
    return json.loads(THRESH_PATH.read_text())


def _res(name, value, threshold, passed, detail=""):
    return {"check": name, "value": float(value) if np.isfinite(value) else float("inf"),
            "threshold": float(threshold), "passed": bool(passed), "detail": detail}


def _fail(name, err):
    return {"check": name, "value": float("inf"), "threshold": 0.0, "passed": False,
            "detail": f"execution failed: {err}"}


# ---------------- feedback set ----------------
def fb_invariant_region(path, th):
    r = run_candidate(path, MAIN)
    if not r.ok:
        return _fail("invariant_region", r.error)
    U = r.U
    viol = max(float(np.nanmax(-U)), float(np.nanmax(U - 1.0)), 0.0)
    if not np.isfinite(U).all():
        viol = float("inf")
    return _res("invariant_region", viol, th["invariant_region"], viol <= th["invariant_region"],
                "max violation of 0<=u<=1 over all times")


def fb_pde_residual(path, th):
    r = run_candidate(path, MAIN)
    if not r.ok:
        return _fail("pde_residual", r.error)
    x, t, U = r.x, r.t, r.U
    dx = x[1] - x[0]
    ut = (U[2:] - U[:-2]) / (t[2:] - t[:-2])[:, None]
    uxx = (U[1:-1, 2:] - 2 * U[1:-1, 1:-1] + U[1:-1, :-2]) / dx**2
    u = U[1:-1, 1:-1]
    res = ut[:, 1:-1] - (MAIN["D"] * uxx[:, :] + MAIN["r"] * u * (1 - u))
    val = float(np.sqrt(np.mean(res**2)))
    return _res("pde_residual", val, th["pde_residual"], val <= th["pde_residual"],
                "RMS interior residual u_t - D u_xx - r u(1-u)")


def fb_boundary_flux(path, th):
    r = run_candidate(path, MAIN)
    if not r.ok:
        return _fail("boundary_flux", r.error)
    U, dx = r.U, r.x[1] - r.x[0]
    fl = (-3 * U[:, 0] + 4 * U[:, 1] - U[:, 2]) / (2 * dx)
    fr = (3 * U[:, -1] - 4 * U[:, -2] + U[:, -3]) / (2 * dx)
    val = float(max(np.abs(fl).max(), np.abs(fr).max()))
    return _res("boundary_flux", val, th["boundary_flux"], val <= th["boundary_flux"],
                "max one sided boundary gradient, no flux requires 0")


def fb_mass_balance(path, th):
    r = run_candidate(path, MAIN)
    if not r.ok:
        return _fail("mass_balance", r.error)
    x, t, U = r.x, r.t, r.U
    M = np.trapezoid(U, x, axis=1)
    src = np.trapezoid(MAIN["r"] * U * (1 - U), x, axis=1)
    dM = np.diff(M) / np.diff(t)
    mid = 0.5 * (src[1:] + src[:-1])
    val = float(np.max(np.abs(dM - mid)) / MAIN["L"])
    return _res("mass_balance", val, th["mass_balance"], val <= th["mass_balance"],
                "max |dM/dt - integral r u(1-u)| per unit length")


FEEDBACK = [fb_invariant_region, fb_pde_residual, fb_boundary_flux, fb_mass_balance]


# ---------------- held-out set ----------------
def ho_oracle_agreement(path, th):
    r = run_candidate(path, MAIN)
    if not r.ok:
        return _fail("oracle_agreement", r.error)
    try:
        O = oracle_solve(MAIN["D"], MAIN["r"], MAIN["L"], MAIN["nx"], np.array([0.0, MAIN["T"]]))
    except Exception as e:  # unstable candidates can still be compared; oracle is independent
        return _fail("oracle_agreement", str(e))
    val = float(np.sqrt(np.mean((r.U[-1] - O[-1]) ** 2)))
    return _res("oracle_agreement", val, th["oracle_agreement"], val <= th["oracle_agreement"],
                "L2 grid RMS difference to spectral oracle at final time")


def ho_analytic_heat(path, th):
    L, nx, T, D = 60.0, 240, 10.0, 1.0
    r = run_candidate(path, dict(D=D, r=0.0, L=L, nx=nx, T=T, u0_kind="cosine"))
    if not r.ok:
        return _fail("analytic_heat", r.error)
    x = r.x
    exact = 0.5 + 0.2 * np.cos(np.pi * x / L) * np.exp(-D * (np.pi / L) ** 2 * r.t[-1])
    val = float(np.max(np.abs(r.U[-1] - exact)))
    return _res("analytic_heat", val, th["analytic_heat"], val <= th["analytic_heat"],
                "max error vs exact decaying cosine mode with no reaction")


def ho_analytic_logistic(path, th):
    L, nx, T, rr, u00 = 60.0, 240, 10.0, 1.0, 0.3
    r = run_candidate(path, dict(D=1.0, r=rr, L=L, nx=nx, T=T, u0_kind="uniform", u0_value=u00))
    if not r.ok:
        return _fail("analytic_logistic", r.error)
    exact = 1.0 / (1.0 + (1.0 / u00 - 1.0) * np.exp(-rr * r.t[-1]))
    val = float(np.max(np.abs(r.U[-1] - exact)))
    return _res("analytic_logistic", val, th["analytic_logistic"], val <= th["analytic_logistic"],
                "max error vs exact logistic solution for spatially uniform data")


def ho_wave_speed(path, th):
    D, rr, L, nx, T = 1.0, 1.0, 120.0, 480, 40.0
    r = run_candidate(path, dict(D=D, r=rr, L=L, nx=nx, T=T))
    if not r.ok:
        return _fail("wave_speed", r.error)
    x, t, U = r.x, r.t, r.U
    i0, i1 = int(0.5 * (len(t) - 1)), len(t) - 1

    def front(u):
        j = int(np.argmax(u < 0.5))
        if j == 0:
            return np.nan
        return x[j - 1] + (u[j - 1] - 0.5) / (u[j - 1] - u[j]) * (x[j] - x[j - 1])

    f0, f1 = front(U[i0]), front(U[i1])
    speed = (f1 - f0) / (t[i1] - t[i0])
    expected = 2.0 * np.sqrt(D * rr)
    val = abs(speed - expected) / expected if np.isfinite(speed) else float("inf")
    return _res("wave_speed", val, th["wave_speed"], val <= th["wave_speed"],
                f"relative error of measured speed {speed:.4f} vs 2 sqrt(rD)={expected:.4f}")


def ho_stability_probe(path, th):
    """Linear growth probe: tiny noise on u=1 state must not grow beyond a bound."""
    L, nx, T = 60.0, 240, 10.0
    x = np.linspace(0, L, nx + 1)
    rng = np.random.default_rng(0)
    noise = 1e-6 * rng.standard_normal(nx + 1)
    r = run_candidate(path, dict(D=1.0, r=1.0, L=L, nx=nx, T=T, u0_kind="uniform_noise",
                                 u0_value=1.0, noise_seed=0))
    if not r.ok:
        return _fail("stability_probe", r.error)
    dev = float(np.max(np.abs(r.U[-1] - 1.0)))
    growth = dev / 1e-6
    return _res("stability_probe", growth, th["stability_probe"], growth <= th["stability_probe"],
                "amplification of 1e-6 noise about the stable state u=1, must decay")


def ho_default_ic_contract(path, th):
    """AMENDMENT 1 (made after seeing validation results, before any model run, see docs/methodology.md):
    the default initial condition must match the specified profile 0.5(1 - tanh((x-10)/2))."""
    r = run_candidate(path, MAIN)
    if not r.ok:
        return _fail("ic_contract", r.error)
    spec = 0.5 * (1.0 - np.tanh((r.x - 10.0) / 2.0))
    val = float(np.max(np.abs(r.U[0] - spec)))
    return _res("ic_contract", val, th["ic_contract"], val <= th["ic_contract"],
                "max deviation of the initial state from the specified profile")


HELDOUT = [ho_default_ic_contract, ho_oracle_agreement, ho_analytic_heat, ho_analytic_logistic, ho_wave_speed, ho_stability_probe]


def run_set(path, checks):
    th = thresholds()
    return [c(path, th) for c in checks]


def all_passed(results):
    return all(r["passed"] for r in results)
