"""Evaluate two Fisher-KPP implementations using the isolated candidate runner."""

import argparse
import hashlib
import json
import platform
import subprocess

import numpy as np
import scipy

from mutations.generate import ROOT
from verification import checks
from verification import runner
from verification.oracle import oracle_solve


IMPLEMENTATIONS = {
    "numpy_forward_euler": ROOT / "benchmarks/fisher_kpp/reference_solver.py",
    "scipy_rk45": ROOT / "benchmarks/fisher_kpp/scipy_ivp.py",
}
GRID_SIZES = (60, 120, 240)


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(path):
    feedback = checks.run_set(path, checks.FEEDBACK)
    heldout = checks.run_set(path, checks.HELDOUT)
    for result in feedback + heldout:
        if result.get("detail", "").startswith("execution failed:"):
            raise RuntimeError(f"{path.name}: {result['check']}: {result['detail']}")
    errors = []
    for nx in GRID_SIZES:
        candidate = runner.run_candidate(path, dict(D=1.0, r=1.0, L=60.0, nx=nx, T=10.0))
        if not candidate.ok:
            raise RuntimeError(f"{path.name}, nx={nx}: {candidate.error}")
        oracle = oracle_solve(1.0, 1.0, 60.0, nx, candidate.t[[0, -1]])
        error = float(np.sqrt(np.mean((candidate.U[-1] - oracle[-1]) ** 2)))
        if not np.isfinite(error) or error <= 0:
            raise RuntimeError(f"{path.name}, nx={nx}: invalid refinement error {error}")
        errors.append(error)
    return {
        "source_sha256": sha256_file(path),
        "feedback": feedback,
        "heldout": heldout,
        "refinement": {
            "problem": {"D": 1.0, "r": 1.0, "L": 60.0, "T": 10.0},
            "nx": list(GRID_SIZES),
            "oracle_rms": errors,
            "observed_orders": [float(np.log2(errors[index] / errors[index + 1])) for index in range(len(errors) - 1)],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="scientific-correctness-benchmark:library-scipy")
    args = parser.parse_args()
    image = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", args.image],
                           capture_output=True, text=True, check=True).stdout.strip()
    runner.SANDBOX_IMAGE = args.image
    report = {
        "scope": "Implementation-level Fisher-KPP validation, not a library ranking",
        "sandbox_image": args.image,
        "sandbox_image_id": image,
        "thresholds_sha256": sha256_file(checks.THRESH_PATH),
        "host_python": platform.python_version(),
        "host_numpy": np.__version__,
        "host_scipy": scipy.__version__,
        "implementations": {name: evaluate(path) for name, path in IMPLEMENTATIONS.items()},
        "not_implemented": ["jax", "petsc", "physicsnemo"],
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()