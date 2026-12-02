"""Minimal candidate execution worker for the isolated Docker sandbox."""

import importlib.util
import json
import resource
import sys

import numpy as np


def main():
    candidate_path, config_json, output_path = sys.argv[1:4]

    try:
        resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    except (AttributeError, OSError, ValueError):
        pass

    spec = importlib.util.spec_from_file_location("candidate", candidate_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load candidate")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    config = json.loads(config_json)
    if "u0_kind" in config:
        kind = config.pop("u0_kind")
        nx = config["nx"]
        x = np.linspace(0.0, config["L"], nx + 1)
        if kind == "uniform":
            config["u0"] = np.full(nx + 1, config.pop("u0_value"))
        elif kind == "uniform_noise":
            rng = np.random.default_rng(config.pop("noise_seed"))
            config["u0"] = np.full(nx + 1, config.pop("u0_value")) + 1e-6 * rng.standard_normal(nx + 1)
        elif kind == "cosine":
            config["u0"] = 0.5 + 0.2 * np.cos(np.pi * x / config["L"])

    x, t, U = module.solve(**config)
    np.savez(output_path, x=np.asarray(x, float), t=np.asarray(t, float), U=np.asarray(U, float))


if __name__ == "__main__":
    main()
