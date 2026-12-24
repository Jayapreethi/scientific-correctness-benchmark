import numpy as np
import pytest

from experiments.evaluate_ml_libraries import baselines, input_scaling, make_dataset, metrics


def test_logistic_dataset_is_reproducible_disjoint_and_exact():
    train_x, train_y, test_x, test_y = make_dataset()
    repeated = make_dataset()
    assert all(np.array_equal(value, other) for value, other in zip((train_x, train_y, test_x, test_y), repeated))
    assert train_x.shape == (256, 2) and test_x.shape == (128, 2)
    assert not set(map(tuple, train_x)) & set(map(tuple, test_x))
    for features, target in ((train_x, train_y), (test_x, test_y)):
        initial, time = features.T
        exact = 1.0 / (1.0 + (1.0 / initial - 1.0) * np.exp(-time))
        assert np.allclose(target, exact)
        assert np.all((target >= initial) & (target <= 1.0))


def test_exact_predictor_has_negligible_error_and_residual():
    _, _, test_x, test_y = make_dataset()

    def exact(features):
        initial, time = features.T
        return initial / (initial + (1.0 - initial) * np.exp(-time))

    result = metrics(exact, test_x, test_y)
    assert result["heldout_rms_error"] < 1e-14
    assert result["initial_condition_max_abs_error"] < 1e-14
    assert result["heldout_outside_unit_interval"] == 0
    assert result["logistic_residual_rms"] < 1e-7


def test_baselines_and_raw_violation_magnitude():
    train_x, train_y, test_x, test_y = make_dataset()
    baseline = baselines(train_y, test_x, test_y)
    assert np.isclose(baseline["training_mean"]["heldout_rms_error"],
                      np.sqrt(np.mean((train_y.mean() - test_y) ** 2)))
    assert np.isclose(baseline["initial_value"]["heldout_rms_error"],
                      np.sqrt(np.mean((test_x[:, 0] - test_y) ** 2)))
    result = metrics(lambda features: np.full(len(features), 1.2), test_x, test_y)
    assert result["heldout_outside_unit_interval"] == 128
    assert np.isclose(result["max_bound_violation"], 0.2)
    assert result["raw_predictions"] == [1.2] * 128


def test_training_only_input_scaling():
    train_x, _, test_x, _ = make_dataset()
    mean, scale = input_scaling(train_x[:200])
    assert np.allclose(((train_x[:200] - mean) / scale).mean(axis=0), 0.0)
    assert np.allclose(((train_x[:200] - mean) / scale).std(axis=0), 1.0)
    assert np.allclose(((test_x - mean) / scale) * scale + mean, test_x)
    with pytest.raises(ValueError, match="nonconstant"):
        input_scaling(np.ones((4, 2)))