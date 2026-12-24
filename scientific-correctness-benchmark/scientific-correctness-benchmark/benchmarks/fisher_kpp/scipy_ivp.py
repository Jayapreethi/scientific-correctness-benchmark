"""Fisher-KPP method-of-lines implementation using SciPy's RK45 integrator."""

import numpy as np
from scipy.integrate import solve_ivp


def solve(D, r, L, nx, T, u0=None, source=None):
    x = np.linspace(0.0, L, nx + 1)
    dx = L / nx
    steps = max(1, int(np.ceil(T / min(0.4 * dx**2 / D, 0.1))))
    t = np.linspace(0.0, T, steps + 1)
    initial = 0.5 * (1.0 - np.tanh((x - 10.0) / 2.0)) if u0 is None else np.asarray(u0, dtype=float)

    def rhs(time, state):
        laplacian = np.empty_like(state)
        laplacian[1:-1] = (state[2:] - 2.0 * state[1:-1] + state[:-2]) / dx**2
        laplacian[0] = 2.0 * (state[1] - state[0]) / dx**2
        laplacian[-1] = 2.0 * (state[-2] - state[-1]) / dx**2
        derivative = D * laplacian + r * state * (1.0 - state)
        if source is not None:
            derivative = derivative + source(x, time)
        return derivative

    result = solve_ivp(rhs, (0.0, T), initial, method="RK45", t_eval=t, rtol=1e-8, atol=1e-10)
    if not result.success:
        raise RuntimeError(result.message)
    return x, result.t, result.y.T