"""Cross-validated DepMap baseline-expression to gene-effect feasibility gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from depmap_response_aligned_loco import pca_coordinates


ALPHAS = (1.0, 10.0, 100.0, 1000.0)
SEED = 20260923


def rank_percentiles(matrix: np.ndarray) -> np.ndarray:
    """Within-row average ranks, robust to monotone sample-scale changes."""
    output = np.empty_like(matrix, dtype=np.float64)
    n_genes = matrix.shape[1]
    for row_index, row in enumerate(matrix):
        if not np.all(np.isfinite(row)):
            raise ValueError("rank transform requires finite expression values")
        order = np.argsort(row, kind="mergesort")
        sorted_values = row[order]
        boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_values) != 0) + 1, n_genes]
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            output[row_index, order[start:stop]] = (start + stop - 1) / (2 * max(n_genes - 1, 1))
    return output


def folds(n: int, n_folds: int, seed: int) -> list[np.ndarray]:
    return [np.asarray(part, dtype=int) for part in np.array_split(np.random.default_rng(seed).permutation(n), n_folds)]


def design(train: np.ndarray, test: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    mean = np.nanmean(train, axis=0, keepdims=True)
    scale = np.nanstd(train, axis=0, keepdims=True)
    scale[~np.isfinite(scale) | (scale < 1e-8)] = 1.0
    train_clean = np.where(np.isfinite(train), train, mean)
    test_clean = np.where(np.isfinite(test), test, mean)
    train_scaled = (train_clean - mean) / scale
    test_scaled = (test_clean - mean) / scale
    return pca_coordinates(train_scaled, test_scaled, rank=50, seed=seed)


def predict(train_x: np.ndarray, test_x: np.ndarray, train_y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    mean = np.nanmean(train_y, axis=0)
    if not np.all(np.isfinite(mean)):
        raise ValueError("at least one target gene has no training gene-effect values")
    y = np.where(np.isfinite(train_y), train_y, mean[None, :])
    coef = np.linalg.solve(train_x.T @ train_x + alpha * np.eye(train_x.shape[1]), train_x.T @ (y - mean))
    return mean + test_x @ coef, mean


def relative_sse(truth: np.ndarray, prediction: np.ndarray, baseline: np.ndarray) -> float:
    mask = np.isfinite(truth)
    error = float(np.sum((truth[mask] - prediction[mask]) ** 2))
    reference = np.broadcast_to(baseline, truth.shape)
    baseline_error = float(np.sum((truth[mask] - reference[mask]) ** 2))
    return 1.0 - error / baseline_error


def audit(input_path: Path, transform: str = "raw") -> dict:
    with np.load(input_path, allow_pickle=False) as data:
        x = np.asarray(data["baseline_expression"], dtype=np.float64)
        y = np.asarray(data["gene_effect"], dtype=np.float64)
        model_ids = np.asarray(data["model_ids"], dtype=str)
        perturbation_genes = np.asarray(data["perturbation_genes"], dtype=str)
    if x.shape[0] != y.shape[0] or len(model_ids) != len(x):
        raise ValueError("paired matrix row mismatch")
    if transform == "rank":
        x = rank_percentiles(x)
    elif transform != "raw":
        raise ValueError("transform must be raw or rank")
    outer = folds(len(x), 3, SEED)
    predictions = np.full_like(y, np.nan)
    baselines = np.full_like(y, np.nan)
    permuted = np.full_like(y, np.nan)
    rows = []
    for outer_fold, test_indices in enumerate(outer):
        train_indices = np.setdiff1d(np.arange(len(x)), test_indices)
        inner = folds(len(train_indices), 3, SEED + outer_fold + 1)
        inner_scores = {alpha: [] for alpha in ALPHAS}
        for inner_fold, validation_local in enumerate(inner):
            validation_indices = train_indices[validation_local]
            fit_indices = np.setdiff1d(train_indices, validation_indices)
            fit_x, val_x = design(x[fit_indices], x[validation_indices], SEED + 100 * outer_fold + inner_fold)
            for alpha in ALPHAS:
                predicted, baseline = predict(fit_x, val_x, y[fit_indices], alpha)
                inner_scores[alpha].append(relative_sse(y[validation_indices], predicted, baseline))
        selected = max(ALPHAS, key=lambda alpha: (np.mean(inner_scores[alpha]), -alpha))
        fit_x, test_x = design(x[train_indices], x[test_indices], SEED + 1000 + outer_fold)
        predicted, baseline = predict(fit_x, test_x, y[train_indices], selected)
        # Shuffle only training model-effect pairing, preserving effect marginals.
        shuffled_y = y[train_indices][np.random.default_rng(SEED + 2000 + outer_fold).permutation(len(train_indices))]
        negative, _ = predict(fit_x, test_x, shuffled_y, selected)
        predictions[test_indices] = predicted
        baselines[test_indices] = baseline
        permuted[test_indices] = negative
        rows.append({
            "outer_fold": outer_fold,
            "n_train_models": len(train_indices),
            "n_test_models": len(test_indices),
            "selected_alpha": selected,
            "inner_mean_relative_sse_improvement": float(np.mean(inner_scores[selected])),
            "outer_relative_sse_improvement": relative_sse(y[test_indices], predicted, baseline),
            "outer_permuted_relative_sse_improvement": relative_sse(y[test_indices], negative, baseline),
        })
    mask = np.isfinite(y)
    target_sse = np.nansum(np.where(mask, (y - predictions) ** 2, np.nan), axis=0)
    baseline_sse = np.nansum(np.where(mask, (y - baselines) ** 2, np.nan), axis=0)
    gene_r2 = 1.0 - target_sse / np.maximum(baseline_sse, 1e-12)
    total_prediction_sse = float(np.nansum(np.where(mask, (y - predictions) ** 2, np.nan)))
    total_baseline_sse = float(np.nansum(np.where(mask, (y - baselines) ** 2, np.nan)))
    return {
        "status": "source_external_depmap_model_holdout_only_not_perturbseq_test",
        "input": str(input_path),
        "expression_transform": transform,
        "n_models": len(model_ids),
        "n_expression_features": x.shape[1],
        "n_perturbation_targets": len(perturbation_genes),
        "n_observed_effect_values": int(np.sum(mask)),
        "outer_folds": rows,
        "overall_relative_sse_improvement": 1.0 - total_prediction_sse / total_baseline_sse,
        "fraction_genes_positive_r2": float(np.mean(gene_r2 > 0)),
        "median_gene_r2": float(np.median(gene_r2)),
        "permuted_overall_relative_sse_improvement": relative_sse(y, permuted, baselines),
        "gate_pass": bool(np.mean([row["outer_relative_sse_improvement"] for row in rows]) > 0.02 and np.mean(gene_r2 > 0) > 0.5 and relative_sse(y, permuted, baselines) <= 0),
        "note": "Random model-ID holdout tests interpolative transfer within DepMap, not lineage-held-out or Perturb-seq context transfer. All standardization, PCA, and missing-value filling are train-fold local.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transform", choices=("raw", "rank"), default="raw")
    args = parser.parse_args()
    result = audit(args.input, args.transform)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("overall_relative_sse_improvement", "fraction_genes_positive_r2", "median_gene_r2", "permuted_overall_relative_sse_improvement", "gate_pass")}, indent=2))


if __name__ == "__main__":
    main()
