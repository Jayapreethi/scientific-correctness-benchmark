"""Matched neural-network experiments on the uniform Fisher-KPP solution."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from experiments.evaluate_ml_libraries import baselines, input_scaling, make_dataset, metrics


def initial_parameters(seed):
    generator = np.random.default_rng(seed)
    dimensions = (2, 32, 32, 1)
    parameters = []
    for inputs, outputs in zip(dimensions, dimensions[1:]):
        limit = np.sqrt(6.0 / (inputs + outputs))
        weights = generator.uniform(-limit, limit, (inputs, outputs))
        parameters.append((weights, np.zeros(outputs)))
    return parameters


def numpy_forward(parameters, features):
    values = features
    for weights, bias in parameters[:-1]:
        values = np.tanh(values @ weights + bias)
    weights, bias = parameters[-1]
    return values @ weights + bias


def train_jax(parameters, features, target, dtype):
    import jax

    jax.config.update("jax_enable_x64", dtype == "float64")
    if jax.default_backend() != "cpu":
        raise RuntimeError("matched stack experiment requires the JAX CPU backend")
    import jax.numpy as jnp
    from jax.example_libraries import optimizers

    data_type = jnp.float64 if dtype == "float64" else jnp.float32
    initial = [(jnp.asarray(weights, dtype=data_type), jnp.asarray(bias, dtype=data_type))
               for weights, bias in parameters]

    def forward(weights, values):
        for matrix, bias in weights[:-1]:
            values = jnp.tanh(values @ matrix + bias)
        return values @ weights[-1][0] + weights[-1][1]

    init, update, get_parameters = optimizers.adam(0.001)
    state = init(initial)
    input_tensor = jnp.asarray(features, dtype=data_type)
    target_tensor = jnp.asarray(target[:, None], dtype=data_type)
    initial_output = np.asarray(forward(initial, input_tensor))

    @jax.jit
    def step(index, optimizer_state):
        def loss(weights):
            return jnp.mean((forward(weights, input_tensor) - target_tensor) ** 2)
        return update(index, jax.grad(loss)(get_parameters(optimizer_state)), optimizer_state)

    for index in range(300):
        state = step(index, state)
    trained = get_parameters(state)
    return lambda values: np.asarray(forward(trained, jnp.asarray(values, dtype=data_type))), initial_output, jax.__version__


def logistic_residual_torch(model, inputs, time_scale):
    import torch

    prediction = model(inputs)
    gradient = torch.autograd.grad(prediction.sum(), inputs, create_graph=True)[0]
    return gradient[:, 1:2] / time_scale - prediction * (1.0 - prediction)


def train_torch(parameters, features, target, physicsnemo=False, residual_weight=0.0, time_scale=1.0):
    import torch

    torch.set_num_threads(1)
    if physicsnemo:
        from physicsnemo.models.mlp.fully_connected import FullyConnected

        model = FullyConnected(in_features=2, out_features=1, layer_size=32, num_layers=2, activation_fn="tanh")
        linear_layers = (model.layers[0].linear, model.layers[1].linear, model.final_layer.linear)
    else:
        model = torch.nn.Sequential(torch.nn.Linear(2, 32), torch.nn.Tanh(),
                                    torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
        linear_layers = (model[0], model[2], model[4])
    with torch.no_grad():
        for layer, (weights, bias) in zip(linear_layers, parameters):
            layer.weight.copy_(torch.tensor(weights.T, dtype=torch.float32))
            layer.bias.copy_(torch.tensor(bias, dtype=torch.float32))
    input_tensor = torch.tensor(features, dtype=torch.float32)
    target_tensor = torch.tensor(target[:, None], dtype=torch.float32)
    initial_output = model(input_tensor).detach().numpy()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-8)
    for index in range(300):
        optimizer.zero_grad()
        loss = torch.mean((model(input_tensor) - target_tensor) ** 2)
        if residual_weight:
            differentiable_inputs = input_tensor.detach().requires_grad_(True)
            residual = logistic_residual_torch(model, differentiable_inputs, time_scale)
            loss = loss + residual_weight * torch.mean(residual**2)
        loss.backward()
        optimizer.step()

    def predict(values):
        with torch.no_grad():
            return model(torch.tensor(values, dtype=torch.float32)).numpy()

    return predict, initial_output, torch.__version__


def run(backend, seed):
    train_x, train_y, test_x, test_y = make_dataset()
    fit_x, fit_y = train_x[:200], train_y[:200]
    mean, scale = input_scaling(fit_x)
    fit_scaled = (fit_x - mean) / scale
    parameters = initial_parameters(seed)
    if backend in ("jax32", "jax64"):
        predict, initial_output, version = train_jax(parameters, fit_scaled, fit_y,
                                                      "float64" if backend == "jax64" else "float32")
    elif backend in ("torch", "physicsnemo_data", "physicsnemo_physics"):
        is_physicsnemo = backend.startswith("physicsnemo_")
        residual_weight = 1.0 if backend == "physicsnemo_physics" else 0.0
        predict, initial_output, version = train_torch(parameters, fit_scaled, fit_y, physicsnemo=is_physicsnemo,
                                                       residual_weight=residual_weight, time_scale=float(scale[1]))
    else:
        raise ValueError(f"unknown backend: {backend}")
    reference = numpy_forward(parameters, fit_scaled)
    initial_difference = float(np.max(np.abs(initial_output - reference)))
    if initial_difference > 1e-5:
        raise RuntimeError(f"initial network differs from reference: {initial_difference}")
    weight_hash = hashlib.sha256(b"".join(array.tobytes() for pair in parameters for array in pair)).hexdigest()
    return {
        "backend": backend, "version": version, "model_seed": seed, "dataset_seed": 42,
        "dtype": "float64" if backend == "jax64" else "float32", "device": "cpu",
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "experiment_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "dataset_module_sha256": hashlib.sha256(Path(__file__).with_name("evaluate_ml_libraries.py").read_bytes()).hexdigest(),
        "settings": {"layers": [2, 32, 32, 1], "activation": "tanh", "optimizer": "adam",
                     "learning_rate": 0.001, "adam_epsilon": 1e-8, "full_batch_updates": 300,
                     "physics_residual_weight": 1.0 if backend == "physicsnemo_physics" else 0.0},
        "physicsnemo_version": __import__("physicsnemo").__version__ if backend.startswith("physicsnemo_") else None,
        "initial_parameters_sha256": weight_hash, "initial_forward_max_abs_difference": initial_difference,
        "train_size": len(fit_x), "heldout_size": len(test_x), "scaling_mean": mean.tolist(),
        "scaling_std": scale.tolist(), "heldout_features": test_x.tolist(), "heldout_targets": test_y.tolist(),
        "baselines": baselines(fit_y, test_x, test_y),
        "metrics": metrics(lambda values: predict((values - mean) / scale), test_x, test_y),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("jax32", "jax64", "torch", "physicsnemo_data", "physicsnemo_physics"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output")
    args = parser.parse_args()
    report = json.dumps(run(args.backend, args.seed), indent=2, allow_nan=False)
    if args.output:
        with open(args.output, "x", encoding="utf-8") as output:
            output.write(report + "\n")
    else:
        print(report)


if __name__ == "__main__":
    main()