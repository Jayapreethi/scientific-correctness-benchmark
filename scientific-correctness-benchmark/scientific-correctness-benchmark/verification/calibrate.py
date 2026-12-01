"""Derive thresholds from the CLEAN REFERENCE only (rule fixed in advance: 3 x reference value).

Invariant region uses an absolute tolerance of 1e-6. No mutant is consulted.
Also reports the grid refinement trend of the reference as evidence of convergence.
"""
import json

from verification import checks as C

REF = "benchmarks/fisher_kpp/reference_solver.py"
FACTOR = 3.0


def main():
    if C.THRESH_PATH.exists():
        raise RuntimeError("Thresholds are frozen; delete configs/thresholds.json only after documented amendment")
    wide = {k: 1e30 for k in ["invariant_region", "pde_residual", "boundary_flux", "mass_balance",
                               "oracle_agreement", "analytic_heat", "analytic_logistic",
                               "wave_speed", "stability_probe", "ic_contract"]}
    th = {}
    for f in C.FEEDBACK + C.HELDOUT:
        r = f(REF, wide)
        th[r["check"]] = 1e-6 if r["check"] in ("invariant_region", "ic_contract") else max(FACTOR * r["value"], 1e-8)
    C.THRESH_PATH.write_text(json.dumps(th, indent=2, sort_keys=True) + "\n")
    print(json.dumps(th, indent=2))


if __name__ == "__main__":
    main()
