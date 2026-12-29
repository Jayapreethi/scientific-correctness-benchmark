"""Exploratory spatial Fisher-KPP surrogate evaluation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def spatial_metrics(values, reference, x, t, train_mask, diffusion, reaction):
    values = np.asarray(values, dtype=float)
    reference = np.asarray(reference, dtype=float)
    train_mask = np.asarray(train_mask, dtype=bool)
    if values.shape != (len(t), len(x)) or reference.shape != values.shape or train_mask.shape != values.shape:
        raise ValueError("incompatible spatial grid shapes")
    if not np.isfinite(values).all() or not np.isfinite(reference).all() or np.all(train_mask):
        raise ValueError("non-finite values or no held-out points")
    dx = x[1] - x[0]
    dt = t[1] - t[0]
    time_derivative = (values[2:, 1:-1] - values[:-2, 1:-1]) / (2 * dt)
    spatial_derivative = (values[1:-1, 2:] - 2 * values[1:-1, 1:-1] + values[1:-1, :-2]) / dx**2
    interior = values[1:-1, 1:-1]
    residual = time_derivative - diffusion * spatial_derivative - reaction * interior * (1 - interior)
    left_flux = (-3 * values[:, 0] + 4 * values[:, 1] - values[:, 2]) / (2 * dx)
    right_flux = (3 * values[:, -1] - 4 * values[:, -2] + values[:, -3]) / (2 * dx)
    mass = np.trapezoid(values, x, axis=1)
    source = np.trapezoid(reaction * values * (1 - values), x, axis=1)
    balance = np.diff(mass) / dt - (source[1:] + source[:-1]) / 2
    error = values - reference
    return {
        "heldout_rms_error": float(np.sqrt(np.mean(error[~train_mask] ** 2))),
        "heldout_max_abs_error": float(np.max(np.abs(error[~train_mask]))),
        "grid_outside_unit_interval": int(np.count_nonzero((values < 0) | (values > 1))),
        "grid_max_bound_violation": float(max(0.0, -float(np.min(values)), float(np.max(values)) - 1.0)),
        "initial_condition_max_abs_error": float(np.max(np.abs(error[0]))),
        "grid_interior_pde_residual_rms": float(np.sqrt(np.mean(residual**2))),
        "boundary_gradient_max": float(max(np.max(np.abs(left_flux)), np.max(np.abs(right_flux)))),
        "mass_balance_max_per_length": float(np.max(np.abs(balance)) / (x[-1] - x[0])),
    }


def make_dataset(seed=31415):
    from verification.oracle import oracle_solve

    length, nx, duration, diffusion, reaction = 10.0, 80, 2.0, 0.5, 1.0
    x = np.linspace(0.0, length, nx + 1)
    t = np.linspace(0.0, duration, 41)
    initial = 0.4 + 0.2 * np.cos(np.pi * x / length)
    reference = oracle_solve(diffusion, reaction, length, nx, t, u0=initial)
    generator = np.random.default_rng(seed)
    selected = generator.choice(reference.size, size=256, replace=False)
    train_mask = np.zeros(reference.size, dtype=bool)
    train_mask[selected] = True
    return {"x": x.tolist(), "t": t.tolist(), "reference": reference.tolist(),
            "train_mask": train_mask.reshape(reference.shape).tolist(), "dataset_seed": seed,
            "parameters": {"D": diffusion, "r": reaction, "L": length, "T": duration, "nx": nx}}


def spatial_residual_torch(model, inputs, x_scale, time_scale, diffusion, reaction):
    import torch

    prediction = model(inputs)
    gradient = torch.autograd.grad(prediction.sum(), inputs, create_graph=True)[0]
    spatial_gradient = gradient[:, 0:1] / x_scale
    spatial_second = torch.autograd.grad(spatial_gradient.sum(), inputs, create_graph=True)[0][:, 0:1] / x_scale
    return gradient[:, 1:2] / time_scale - diffusion * spatial_second - reaction * prediction * (1.0 - prediction)


def train_physics(parameters, features, target, x_scale, time_scale, diffusion, reaction):
    import torch
    from physicsnemo.models.mlp.fully_connected import FullyConnected

    torch.set_num_threads(1)
    model = FullyConnected(in_features=2, out_features=1, layer_size=32, num_layers=2, activation_fn="tanh")
    layers = (model.layers[0].linear, model.layers[1].linear, model.final_layer.linear)
    with torch.no_grad():
        for layer, (weights, bias) in zip(layers, parameters):
            layer.weight.copy_(torch.tensor(weights.T, dtype=torch.float32))
            layer.bias.copy_(torch.tensor(bias, dtype=torch.float32))
    input_tensor = torch.tensor(features, dtype=torch.float32)
    target_tensor = torch.tensor(target[:, None], dtype=torch.float32)
    initial_output = model(input_tensor).detach().numpy()
    times = torch.linspace(-1.0, 1.0, 41)
    boundary = torch.cat((torch.stack((-torch.ones_like(times), times), dim=1),
                          torch.stack((torch.ones_like(times), times), dim=1)))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-8)
    for iteration in range(300):
        optimizer.zero_grad()
        interior = input_tensor.detach().requires_grad_(True)
        boundary_inputs = boundary.detach().requires_grad_(True)
        residual = spatial_residual_torch(model, interior, x_scale, time_scale, diffusion, reaction)
        boundary_gradient = torch.autograd.grad(model(boundary_inputs).sum(), boundary_inputs,
                                                create_graph=True)[0][:, 0:1] / x_scale
        loss = (torch.mean((model(input_tensor) - target_tensor) ** 2) + torch.mean(residual**2)
                + torch.mean(boundary_gradient**2))
        loss.backward()
        optimizer.step()

    def predict(values):
        with torch.no_grad():
            return model(torch.tensor(values, dtype=torch.float32)).numpy()

    return predict, initial_output, torch.__version__


def evaluate(dataset, backend, seed):
    from experiments.compare_ml_stacks import initial_parameters, numpy_forward, train_jax, train_torch

    x = np.asarray(dataset["x"], dtype=float)
    t = np.asarray(dataset["t"], dtype=float)
    reference = np.asarray(dataset["reference"], dtype=float)
    mask = np.asarray(dataset["train_mask"], dtype=bool)
    parameters = dataset["parameters"]
    time_grid, spatial_grid = np.meshgrid(t, x, indexing="ij")
    features = np.column_stack((spatial_grid.ravel() / (parameters["L"] / 2) - 1,
                                time_grid.ravel() / (parameters["T"] / 2) - 1))
    fit_features = features[mask.ravel()]
    fit_target = reference[mask]
    weights = initial_parameters(seed)
    if backend in ("jax32", "jax64"):
        predict, initial_output, version = train_jax(weights, fit_features, fit_target,
                                                      "float64" if backend == "jax64" else "float32")
    elif backend in ("torch", "physicsnemo_data"):
        predict, initial_output, version = train_torch(weights, fit_features, fit_target,
                                                       physicsnemo=backend == "physicsnemo_data")
    elif backend == "physicsnemo_physics":
        predict, initial_output, version = train_physics(weights, fit_features, fit_target, parameters["L"] / 2,
                                                         parameters["T"] / 2, parameters["D"], parameters["r"])
    else:
        raise ValueError(f"unknown backend: {backend}")
    initial_difference = float(np.max(np.abs(initial_output - numpy_forward(weights, fit_features))))
    if initial_difference > 1e-5:
        raise RuntimeError(f"initial network differs from reference: {initial_difference}")
    output = np.asarray(predict(features)).reshape(reference.shape)
    diagnostics = spatial_metrics(output, reference, x, t, mask, parameters["D"], parameters["r"])
    oracle_diagnostics = spatial_metrics(reference, reference, x, t, mask, parameters["D"], parameters["r"])
    return {
        "backend": backend, "version": version,
        "physicsnemo_version": __import__("physicsnemo").__version__ if backend.startswith("physicsnemo_") else None,
        "seed": seed, "dataset_seed": dataset["dataset_seed"], "parameters": parameters,
        "train_points": int(mask.sum()), "heldout_points": int((~mask).sum()),
        "initial_parameters_sha256": hashlib.sha256(b"".join(item.tobytes() for pair in weights for item in pair)).hexdigest(),
        "initial_forward_max_abs_difference": initial_difference,
        "settings": {"architecture": [2, 32, 32, 1], "activation": "tanh", "optimizer": "adam",
                     "learning_rate": 0.001, "updates": 300, "device": "cpu",
                     "dtype": "float64" if backend == "jax64" else "float32",
                     "pde_residual_weight": 1.0 if backend == "physicsnemo_physics" else 0.0,
                     "boundary_residual_weight": 1.0 if backend == "physicsnemo_physics" else 0.0},
        "metrics": diagnostics, "oracle_grid_diagnostics": oracle_diagnostics,
        "raw_predictions": output.tolist(),
        "spatial_module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "stack_module_sha256": hashlib.sha256(Path(__file__).with_name("compare_ml_stacks.py").read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("dataset", "jax32", "jax64", "torch", "physicsnemo_data", "physicsnemo_physics"))
    parser.add_argument("--dataset", help="read the precomputed oracle dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, help="write to a new file without overwriting")
    args = parser.parse_args()
    if args.action == "dataset":
        report = make_dataset()
    else:
        if not args.dataset:
            parser.error("--dataset is required for training")
        dataset_bytes = Path(args.dataset).read_bytes()
        report = evaluate(json.loads(dataset_bytes), args.action, args.seed)
        report["dataset_sha256"] = hashlib.sha256(dataset_bytes).hexdigest()
    with open(args.output, "x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()