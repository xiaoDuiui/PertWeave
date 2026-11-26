import numpy as np

from source_response_manifold_filter_loco import (
    choose_candidate,
    fit_response_manifold,
    protected_response_mask,
    project_response,
    selective_filter,
)


def test_projection_is_idempotent() -> None:
    rng = np.random.default_rng(4)
    source = rng.normal(size=(3, 20, 12))
    mean, basis = fit_response_manifold(source, 5, 17)
    prediction = rng.normal(size=(10, 12))
    once = project_response(prediction, mean, basis)
    twice = project_response(once, mean, basis)
    np.testing.assert_allclose(once, twice, atol=1e-10)


def test_exact_fallback_survives_deg_constraint() -> None:
    rows = [
        {"response_rank": 8, "shrinkage": 0.0, "systema": 0.4, "pearson": 0.3, "rmse": 0.1, "deg_auprc": 0.4},
        {"response_rank": 8, "shrinkage": 0.5, "systema": 0.5, "pearson": 0.4, "rmse": 0.09, "deg_auprc": 0.2},
    ]
    selected = choose_candidate(rows, deg_tolerance=0.01)
    assert selected["shrinkage"] == 0.0


def test_candidate_prefers_higher_systema_when_eligible() -> None:
    rows = [
        {"response_rank": 8, "shrinkage": 0.0, "systema": 0.4, "pearson": 0.3, "rmse": 0.1, "deg_auprc": 0.4},
        {"response_rank": 16, "shrinkage": 0.25, "systema": 0.42, "pearson": 0.31, "rmse": 0.09, "deg_auprc": 0.399},
    ]
    selected = choose_candidate(rows, deg_tolerance=0.002)
    assert selected["response_rank"] == 16


def test_protected_genes_are_not_changed() -> None:
    source = np.zeros((2, 3, 6), dtype=float)
    source[:, :, :2] = 5.0
    mask = protected_response_mask(source, 2)
    assert np.all(mask[:, :2])
    current = np.arange(18, dtype=float).reshape(3, 6)
    projected = np.zeros_like(current)
    filtered = selective_filter(current, projected, mask, 1.0)
    np.testing.assert_allclose(filtered[:, :2], current[:, :2])
    np.testing.assert_allclose(filtered[:, 2:], 0.0)
