"""Condition A: conventional software tests. No physics assertions of any kind.

Checks execution, return types, array shapes, dtypes, finite values, monotone time axis,
and determinism. Domain aware tests live in verification/checks.py, not here.
"""
import numpy as np

from verification.runner import run_candidate

CFG = dict(D=1.0, r=1.0, L=60.0, nx=240, T=20.0)


def run_conventional(path):
    out = {}
    r = run_candidate(path, CFG)
    out["executes"] = r.ok
    if not r.ok:
        out["passed"] = False
        out["error"] = r.error
        return out
    nx, nt = CFG["nx"] + 1, len(r.t)
    out["x_shape"] = r.x.shape == (nx,)
    out["t_monotone"] = bool(np.all(np.diff(r.t) > 0))
    out["U_shape"] = r.U.shape == (nt, nx)
    out["dtype_float"] = r.U.dtype.kind == "f"
    out["finite"] = bool(np.isfinite(r.U).all())
    out["endpoints"] = bool(abs(r.t[0]) < 1e-12 and abs(r.t[-1] - CFG["T"]) < 1e-9)
    r2 = run_candidate(path, CFG)
    out["deterministic"] = bool(r2.ok and np.array_equal(r.U, r2.U))
    out["passed"] = all(v for k, v in out.items() if k != "error")
    return out
