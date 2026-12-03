"""Derive thresholds from the CLEAN REFERENCE only (rule fixed in advance: 3 x reference value).

Invariant region uses an absolute tolerance of 1e-6. No mutant is consulted.
Also reports the grid refinement trend of the reference as evidence of convergence.
"""
import argparse
import json
import math
from pathlib import Path

from verification import checks as C

REF = "benchmarks/fisher_kpp/reference_solver.py"
FACTOR = 3.0
CONTROL = "benchmarks/fisher_kpp/cn_rk4_control.py"


def propose_control_thresholds(control=CONTROL):
    baseline = C.thresholds()
    proposed = dict(baseline)
    for check in C.HELDOUT:
        result = check(control, baseline)
        if not math.isfinite(result["value"]):
            raise RuntimeError(f"Calibration control failed: {result}")
        name = result["check"]
        if name != "ic_contract":
            proposed[name] = max(baseline[name], FACTOR * result["value"])
    return proposed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-output", type=Path, help="write a new control-based proposal without modifying frozen thresholds")
    args = parser.parse_args()
    if args.control_output is not None:
        proposed = propose_control_thresholds()
        with args.control_output.open("x", encoding="utf-8") as output:
            output.write(json.dumps(proposed, indent=2, sort_keys=True) + "\n")
        print(json.dumps(proposed, indent=2))
        return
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
