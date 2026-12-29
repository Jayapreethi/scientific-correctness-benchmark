import numpy as np
import pytest

from experiments.spatial_ml import make_dataset, spatial_metrics


def test_spatial_metrics_match_exact_neumann_heat_mode():
    x = np.linspace(0.0, 10.0, 81)
    t = np.linspace(0.0, 2.0, 41)
    reference = 0.4 + 0.2 * np.exp(-0.5 * (np.pi / 10.0) ** 2 * t[:, None]) * np.cos(np.pi * x / 10.0)
    mask = np.zeros_like(reference, dtype=bool)
    mask[1, 1] = True
    result = spatial_metrics(reference, reference, x, t, mask, 0.5, 0.0)
    assert result["heldout_rms_error"] == 0.0
    assert result["grid_interior_pde_residual_rms"] < 1e-6
    assert result["boundary_gradient_max"] < 1e-5
    assert result["mass_balance_max_per_length"] < 1e-12
    assert result["grid_outside_unit_interval"] == 0


def test_spatial_dataset_has_nonuniform_initial_profile_and_disjoint_points():
    dataset = make_dataset()
    mask = np.asarray(dataset["train_mask"])
    values = np.asarray(dataset["reference"])
    assert values.shape == mask.shape == (41, 81)
    assert mask.sum() == 256 and (~mask).sum() == 3065
    assert np.ptp(values[0]) > 0.39
    assert np.isfinite(values).all()


def test_spatial_metrics_exclude_training_points_from_heldout_error():
    x = np.linspace(0.0, 10.0, 5)
    t = np.linspace(0.0, 2.0, 5)
    reference = np.full((5, 5), 0.5)
    values = reference.copy()
    values[1, 1] = 1.2
    train_mask = np.zeros_like(values, dtype=bool)
    train_mask[1, 1] = True
    result = spatial_metrics(values, reference, x, t, train_mask, 0.5, 1.0)
    assert result["heldout_rms_error"] == 0.0
    assert result["grid_outside_unit_interval"] == 1
    assert np.isclose(result["grid_max_bound_violation"], 0.2)


def test_spatial_metrics_reject_nonfinite_and_empty_holdout():
    x = np.linspace(0.0, 10.0, 5)
    t = np.linspace(0.0, 2.0, 5)
    reference = np.full((5, 5), 0.5)
    with pytest.raises(ValueError, match="held-out"):
        spatial_metrics(reference, reference, x, t, np.ones_like(reference, dtype=bool), 0.5, 1.0)
    invalid = reference.copy()
    invalid[1, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        spatial_metrics(invalid, reference, x, t, np.zeros_like(reference, dtype=bool), 0.5, 1.0)