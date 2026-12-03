"""Independent calibration control using Strang-split CN diffusion and RK4 reaction."""

import numpy as np


def solve(D, r, L, nx, T, u0=None, source=None):
    dx = L / nx
    x = np.linspace(0.0, L, nx + 1)
    nsteps = max(1, int(np.ceil(T / min(0.4 * dx**2 / D, 0.1))))
    dt = T / nsteps
    t = np.linspace(0.0, T, nsteps + 1)
    u = 0.5 * (1.0 - np.tanh((x - 10.0) / 2.0)) if u0 is None else np.array(u0, dtype=float)
    U = np.empty((nsteps + 1, nx + 1))
    U[0] = u
    ratio = 0.5 * dt * D / dx**2
    diagonal = np.full(nx + 1, 1.0 + 2.0 * ratio)
    lower = np.full(nx, -ratio)
    upper = np.full(nx, -ratio)
    lower[-1] *= 2.0
    upper[0] *= 2.0
    for row in range(1, nx + 1):
        lower[row - 1] /= diagonal[row - 1]
        diagonal[row] -= lower[row - 1] * upper[row - 1]

    def reaction_step(state, start, step):
        def rhs(value, time):
            return r * value * (1.0 - value) + (source(x, time) if source is not None else 0.0)

        first = rhs(state, start)
        second = rhs(state + 0.5 * step * first, start + 0.5 * step)
        third = rhs(state + 0.5 * step * second, start + 0.5 * step)
        fourth = rhs(state + step * third, start + step)
        return state + (step / 6.0) * (first + 2.0 * second + 2.0 * third + fourth)

    for index in range(nsteps):
        u = reaction_step(u, t[index], 0.5 * dt)
        right = u.copy()
        right[1:-1] += ratio * (u[2:] - 2.0 * u[1:-1] + u[:-2])
        right[0] += 2.0 * ratio * (u[1] - u[0])
        right[-1] += 2.0 * ratio * (u[-2] - u[-1])
        for row in range(1, nx + 1):
            right[row] -= lower[row - 1] * right[row - 1]
        u[-1] = right[-1] / diagonal[-1]
        for row in range(nx - 1, -1, -1):
            u[row] = (right[row] - upper[row] * u[row + 1]) / diagonal[row]
        u = reaction_step(u, t[index] + 0.5 * dt, 0.5 * dt)
        U[index + 1] = u
    return x, t, U