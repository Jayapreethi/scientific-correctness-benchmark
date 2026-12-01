"""Fisher-KPP solver: u_t = D u_xx + r u (1 - u) on [0, L] with no flux boundaries.

Interface (fixed by the benchmark specification):
    solve(D, r, L, nx, T, u0=None, source=None) -> (x, t, U)
    x: (nx + 1,) node coordinates, t: (nsteps + 1,) times, U: (nsteps + 1, nx + 1)
"""
import numpy as np

CFL = 0.4


def initial_condition(x):
    return 0.5 * (1.0 - np.tanh((x - 10.0) / 2.0))


def laplacian(u, dx):
    lap = np.empty_like(u)
    lap[1:-1] = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / dx**2
    lap[0] = (u[1] - 2.0 * u[0] + u[-1]) / dx**2
    lap[-1] = (u[0] - 2.0 * u[-1] + u[-2]) / dx**2
    return lap


def reaction(u, r):
    return r * u * (1.0 - u)


def solve(D, r, L, nx, T, u0=None, source=None):
    dx = L / nx
    x = np.linspace(0.0, L, nx + 1)
    nsteps = int(np.ceil(T / (CFL * dx**2 / D)))
    dt = T / nsteps
    u = initial_condition(x) if u0 is None else np.array(u0, dtype=float)
    t = np.linspace(0.0, T, nsteps + 1)
    U = np.empty((nsteps + 1, nx + 1))
    U[0] = u
    for n in range(nsteps):
        rhs = D * laplacian(u, dx) + reaction(u, r)
        if source is not None:
            rhs = rhs + source(x, t[n])
        u = u + dt * rhs
        U[n + 1] = u
    return x, t, U
