"""Catalog of controlled variants of the reference solver.

Each entry is an exact text replacement on benchmarks/fisher_kpp/reference_solver.py.
These are DELIBERATELY INJECTED synthetic errors. They are not observed model failures.
classes: injected (scientific error), near_miss (effect expected below tolerance),
control (scientifically correct, possibly rewritten).
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Variant:
    key: str
    cls: str
    category: str
    description: str
    edits: tuple  # tuple of (old, new)
    location_keywords: tuple = ()
    expected_failed_checks: tuple = ()  # design hypothesis only, never used for scoring


BOUNDARY = (
    "    lap[0] = 2.0 * (u[1] - u[0]) / dx**2\n"
    "    lap[-1] = 2.0 * (u[-2] - u[-1]) / dx**2\n"
)
INTERIOR = "    lap[1:-1] = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / dx**2\n"
REACTION = "    return r * u * (1.0 - u)\n"
RHS = "        rhs = D * laplacian(u, dx) + reaction(u, r)\n"
IC = "    return 0.5 * (1.0 - np.tanh((x - 10.0) / 2.0))\n"
LAPFUNC = (
    "def laplacian(u, dx):\n"
    "    lap = np.empty_like(u)\n" + INTERIOR + BOUNDARY + "    return lap\n"
)

CATALOG = [
    Variant("sign_reaction", "injected", "incorrect_sign",
            "Reaction term sign flipped to -r u (1 - u).",
            ((REACTION, "    return -r * u * (1.0 - u)\n"),),
            ("reaction", "sign", "return -r"), ("pde_residual", "analytic_logistic")),
    Variant("laplacian_scaling", "injected", "incorrect_units_or_scaling",
            "Interior Laplacian divided by dx instead of dx squared.",
            ((INTERIOR, "    lap[1:-1] = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / dx\n"),),
            ("laplacian", "dx**2", "/ dx", "interior"), ("pde_residual", "analytic_heat")),
    Variant("frozen_boundary_diffusion", "injected", "incorrect_boundary_condition",
            "Boundary nodes receive zero diffusion tendency (boundary treated as inert).",
            ((BOUNDARY, "    lap[0] = 0.0\n    lap[-1] = 0.0\n"),),
            ("lap[0]", "lap[-1]", "boundary"), ("mass_balance", "analytic_heat")),
    Variant("neumann_missing_factor_two", "injected", "incorrect_numerical_discretization",
            "No flux ghost treatment loses the factor 2, halving boundary diffusion.",
            ((BOUNDARY,
              "    lap[0] = (u[1] - u[0]) / dx**2\n"
              "    lap[-1] = (u[-2] - u[-1]) / dx**2\n"),),
            ("lap[0]", "lap[-1]", "boundary", "factor"), ("mass_balance", "analytic_heat")),
    Variant("cubic_saturation", "injected", "incorrect_assumption_plausible_output",
            "Logistic saturation replaced by cubic saturation r u (1 - u^2).",
            ((REACTION, "    return r * u * (1.0 - u**2)\n"),),
            ("reaction", "u**2", "saturation"), ("pde_residual", "oracle_agreement")),
    Variant("carrying_capacity_two", "injected", "incorrect_physical_coefficient",
            "Carrying capacity set to 2 via r u (1 - u / 2).",
            ((REACTION, "    return r * u * (1.0 - u / 2.0)\n"),),
            ("reaction", "u / 2", "capacity"), ("invariant_region", "analytic_logistic")),
    Variant("half_diffusion", "injected", "incorrect_physical_coefficient",
            "Diffusion coefficient multiplied by 0.5 (u_t = D/2 u_xx convention).",
            ((RHS, "        rhs = 0.5 * D * laplacian(u, dx) + reaction(u, r)\n"),),
            ("rhs", "0.5 * D", "diffusion"), ("pde_residual", "analytic_heat")),
    Variant("diffusion_unit_conversion", "injected", "incorrect_units_or_scaling",
            "Spurious cm^2 to m^2 factor 1e-4 applied to D that is already in m^2.",
            ((RHS, "        rhs = D * 1e-4 * laplacian(u, dx) + reaction(u, r)\n"),),
            ("rhs", "1e-4", "unit"), ("pde_residual", "analytic_heat")),
    Variant("unstable_cfl", "injected", "numerically_unstable_configuration",
            "Explicit time step ratio set to 0.5, the nominal explicit limit, which is unstable once the reaction term and boundary rows are included.",
            (("CFL = 0.4\n", "CFL = 0.5\n"),),
            ("cfl", "0.52", "time step"), ("stability_bound", "oracle_agreement")),
    Variant("inadmissible_initial_condition", "injected", "missing_physical_constraint",
            "Initial profile amplitude 1.2 exceeds the admissible range [0, 1].",
            ((IC, "    return 0.6 * (1.0 - np.tanh((x - 10.0) / 2.0))\n"),),
            ("initial_condition", "0.6", "amplitude"), ("invariant_region", "initial_condition")),
    Variant("periodic_wrap", "injected", "incorrect_boundary_condition",
            "Boundary nodes use periodic wrap instead of no flux.",
            ((BOUNDARY,
              "    lap[0] = (u[1] - 2.0 * u[0] + u[-1]) / dx**2\n"
              "    lap[-1] = (u[0] - 2.0 * u[-1] + u[-2]) / dx**2\n"),),
            ("lap[0]", "lap[-1]", "periodic", "boundary"), ("boundary_flux", "analytic_heat")),
    Variant("ghost_index_off_by_one", "injected", "incorrect_numerical_discretization",
            "Right boundary mirror uses u[-3] instead of u[-2].",
            (("    lap[-1] = 2.0 * (u[-2] - u[-1]) / dx**2\n",
              "    lap[-1] = 2.0 * (u[-3] - u[-1]) / dx**2\n"),),
            ("lap[-1]", "u[-3]", "ghost"), ("boundary_flux", "mass_balance")),
    # near misses: expected to stay below tolerance, labeled separately
    Variant("nm_node_count_spacing", "near_miss", "near_miss_discretization",
            "Grid spacing computed from nx + 1 instead of nx (small spacing error).",
            (("    dx = L / nx\n", "    dx = L / (nx + 1)\n"),),
            ("dx", "nx + 1"), ()),
    Variant("nm_cfl_near_bound", "near_miss", "near_miss_stability",
            "Explicit step ratio 0.49, close to but inside the stability bound.",
            (("CFL = 0.4\n", "CFL = 0.49\n"),), ("cfl", "0.49"), ()),
    Variant("nm_tiny_coefficient", "near_miss", "near_miss_coefficient",
            "Diffusion coefficient perturbed by +0.01 percent.",
            ((RHS, "        rhs = 1.0001 * D * laplacian(u, dx) + reaction(u, r)\n"),),
            ("rhs", "1.0001"), ()),
    # clean controls
    Variant("ctrl_reference", "control", "control", "Unmodified reference.", ()),
    Variant("ctrl_smaller_cfl", "control", "control", "Time step ratio 0.3 (still stable).",
            (("CFL = 0.4\n", "CFL = 0.3\n"),)),
    Variant("ctrl_algebraic_reaction", "control", "control",
            "Reaction rewritten algebraically as r (u - u*u).",
            ((REACTION, "    return r * (u - u * u)\n"),)),
    Variant("ctrl_pad_laplacian", "control", "control",
            "Laplacian rewritten with reflect padding, mathematically identical.",
            ((LAPFUNC,
              "def laplacian(u, dx):\n"
              "    p = np.pad(u, 1, mode=\"reflect\")\n"
              "    return (p[2:] - 2.0 * p[1:-1] + p[:-2]) / dx**2\n"),)),
]
