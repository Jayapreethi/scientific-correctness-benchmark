"""Independent reference solution: Fourier cosine (DCT-I) spectral method of lines.

Neumann boundaries are exact for the cosine basis. Time stepping uses LSODA at tight tolerances.
This shares no code with the finite difference reference solver.
"""
import numpy as np
from scipy.fft import dct, idct
from scipy.integrate import solve_ivp


def spec_initial_condition(x):
    return 0.5 * (1.0 - np.tanh((x - 10.0) / 2.0))


def oracle_solve(D, r, L, nx, t_eval, u0=None):
    x = np.linspace(0.0, L, nx + 1)
    k = np.arange(nx + 1)
    eig = -((np.pi * k / L) ** 2)
    u_init = spec_initial_condition(x) if u0 is None else u0

    def rhs(_, u):
        lap = idct(eig * dct(u, type=1), type=1)
        return D * lap + r * u * (1.0 - u)

    sol = solve_ivp(rhs, (0.0, float(t_eval[-1])), u_init, method="LSODA",
                    t_eval=t_eval, rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T
