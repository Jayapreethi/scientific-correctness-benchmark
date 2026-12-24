import sys
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import compare_ml_stacks
from experiments.compare_ml_stacks import initial_parameters, numpy_forward


def test_shared_initial_weights_and_forward_are_deterministic():
    parameters = initial_parameters(42)
    repeated = initial_parameters(42)
    assert [weights.shape for weights, _ in parameters] == [(2, 32), (32, 32), (32, 1)]
    assert all(np.array_equal(left, right) for pair, other in zip(parameters, repeated)
               for left, right in zip(pair, other))
    assert not np.array_equal(parameters[0][0], initial_parameters(43)[0][0])
    output = numpy_forward(parameters, np.zeros((4, 2)))
    assert output.shape == (4, 1)
    assert np.array_equal(output, np.zeros((4, 1)))


@pytest.mark.parametrize("backend", ["jax32", "jax64", "torch", "physicsnemo_data", "physicsnemo_physics"])
def test_backend_uses_shared_weights_and_correct_loss(monkeypatch, backend):
    calls = []

    def fake_jax(parameters, features, target, dtype):
        calls.append({"dtype": dtype})
        return lambda values: numpy_forward(parameters, values), numpy_forward(parameters, features), "test"

    def fake_torch(parameters, features, target, **kwargs):
        calls.append(kwargs)
        return lambda values: numpy_forward(parameters, values), numpy_forward(parameters, features), "test"

    monkeypatch.setattr(compare_ml_stacks, "train_jax", fake_jax)
    monkeypatch.setattr(compare_ml_stacks, "train_torch", fake_torch)
    monkeypatch.setitem(sys.modules, "physicsnemo", SimpleNamespace(__version__="test"))
    report = compare_ml_stacks.run(backend, 42)
    assert report["initial_forward_max_abs_difference"] == 0.0
    assert report["train_size"] == 200 and report["heldout_size"] == 128
    assert len(report["metrics"]["raw_predictions"]) == 128
    assert report["settings"]["physics_residual_weight"] == (1.0 if backend == "physicsnemo_physics" else 0.0)
    if backend.startswith("physicsnemo_"):
        assert calls[0]["physicsnemo"] is True
        assert calls[0]["residual_weight"] == report["settings"]["physics_residual_weight"]
        assert calls[0]["time_scale"] == report["scaling_std"][1]
    if backend.startswith("jax"):
        assert calls[0]["dtype"] == report["dtype"]