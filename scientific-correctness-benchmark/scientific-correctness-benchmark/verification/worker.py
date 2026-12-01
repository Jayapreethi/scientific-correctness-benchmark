"""Run a candidate solve() in an isolated subprocess and save its output to npz.

Usage: python -m verification.worker CANDIDATE.py CONFIG_JSON OUT.npz
Limits memory and relies on the parent for timeouts. Run untrusted code in a container.
"""
import importlib.util
import json
import sys

import numpy as np


def main():
    path, cfg_json, out = sys.argv[1:4]
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    except ImportError:
        pass  # Windows: no memory limit
    spec = importlib.util.spec_from_file_location("candidate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = json.loads(cfg_json)
    if "u0_kind" in cfg:
        kind = cfg.pop("u0_kind")
        L, nx = cfg["L"], cfg["nx"]
        x = np.linspace(0.0, L, nx + 1)
        if kind == "uniform":
            cfg["u0"] = np.full(nx + 1, cfg.pop("u0_value"))
        elif kind == "uniform_noise":
            rng = np.random.default_rng(cfg.pop("noise_seed"))
            cfg["u0"] = np.full(nx + 1, cfg.pop("u0_value")) + 1e-6 * rng.standard_normal(nx + 1)
        elif kind == "cosine":
            cfg["u0"] = 0.5 + 0.2 * np.cos(np.pi * x / L)
    x, t, U = mod.solve(**cfg)
    np.savez(out, x=np.asarray(x, float), t=np.asarray(t, float), U=np.asarray(U, float))


if __name__ == "__main__":
    main()
