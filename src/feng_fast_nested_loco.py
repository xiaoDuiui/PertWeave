"""Cached implementation of the frozen balanced LOCO baselines.

The inner folds share their control design across methods and alpha values.
Numerical behavior is checked against balanced_loco on a small panel.
"""

from __future__ import annotations

import argparse

import numpy as np

from balanced_loco import EPS, _control_design, balanced_tensor
from benchmark import EffectDataset, evaluate, load_dataset, validate_dataset, write_csv


METHODS = ("balanced_additive_ridge", "balanced_per_perturbation_ridge")


def _score(truth: np.ndarray, prediction: np.ndarray, metric: str) -> tuple[float, float]:
    residual = truth - prediction
    reference = truth.mean(axis=0, keepdims=True) if metric == "systema_pearson_delta" else 0
    left = truth - reference
    right = prediction - reference
    left = left - left.mean(axis=1, keepdims=True)
    right = right - right.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    correlation = np.sum(left * right, axis=1) / np.maximum(denominator, EPS)
    return float(np.mean(correlation)), float(np.sqrt(np.mean(residual * residual)))


def _weights(
    design: np.ndarray,
    penalty: np.ndarray,
    train: list[int],
    target: int,
    alpha: float,
) -> np.ndarray:
    x_train = design[train]
    return design[target] @ np.linalg.solve(
        x_train.T @ x_train + alpha * penalty, x_train.T
    )


def _ridge_predictions(
    source: np.ndarray, weights: np.ndarray
) -> dict[str, np.ndarray]:
    source_copy = source.mean(axis=0)
    context_means = source.mean(axis=1)
    additive = source_copy + weights @ context_means - context_means.mean(axis=0)
    interaction = np.tensordot(weights, source, axes=(0, 0))
    return {
        "balanced_additive_ridge": additive,
        "balanced_per_perturbation_ridge": interaction,
    }


def fast_nested_balanced_loco(
    dataset: EffectDataset,
    alphas: list[float],
    effect_threshold: float = 0.25,
    selection_metric: str = "systema_pearson_delta",
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    validate_dataset(dataset)
    if selection_metric not in {"systema_pearson_delta", "pearson_delta"}:
        raise ValueError("unsupported selection metric")
    if not alphas or any(alpha <= 0 for alpha in alphas):
        raise ValueError("alphas must be nonempty and positive")
    contexts, _, tensor = balanced_tensor(dataset)
    n_contexts = len(contexts)
    if n_contexts < 3:
        raise ValueError("nested LOCO requires at least 3 contexts")
    result_rows: list[dict[str, object]] = []
    tuning_rows: list[dict[str, object]] = []

    for outer_target, target_name in enumerate(contexts):
        outer_train = [index for index in range(n_contexts) if index != outer_target]
        fold_scores = {
            method: {alpha: [] for alpha in alphas} for method in METHODS
        }
        for inner_target in outer_train:
            inner_train = [index for index in outer_train if index != inner_target]
            design, penalty = _control_design(dataset, contexts, inner_train)
            source = tensor[inner_train]
            truth = tensor[inner_target]
            for alpha in alphas:
                weights = _weights(design, penalty, inner_train, inner_target, alpha)
                predictions = _ridge_predictions(source, weights)
                for method in METHODS:
                    fold_scores[method][alpha].append(
                        _score(truth, predictions[method], selection_metric)
                    )

        selected: dict[str, tuple[float, float]] = {}
        for method in METHODS:
            rows = []
            for alpha in alphas:
                values = fold_scores[method][alpha]
                row = {
                    "method": method,
                    "alpha": alpha,
                    "rmse": float(np.mean([value[1] for value in values])),
                    selection_metric: float(np.mean([value[0] for value in values])),
                }
                rows.append(row)
                tuning_rows.append({"outer_target_context": target_name, **row})
            winner = sorted(
                rows,
                key=lambda row: (
                    -float(row[selection_metric]),
                    float(row["rmse"]),
                    float(row["alpha"]),
                ),
            )[0]
            selected[method] = (
                float(winner["alpha"]), float(winner[selection_metric])
            )

        design, penalty = _control_design(dataset, contexts, outer_train)
        source = tensor[outer_train]
        source_copy = source.mean(axis=0)
        control_lookup = {
            str(context): np.asarray(dataset.controls[index], dtype=np.float64)
            for index, context in enumerate(dataset.control_contexts)
        }
        target_control = control_lookup[target_name]
        similarities = [
            float(np.corrcoef(target_control, control_lookup[contexts[index]])[0, 1])
            for index in outer_train
        ]
        nearest = int(np.argmax(similarities))
        predictions = {
            "zero": np.zeros_like(source_copy),
            "train_mean": np.repeat(
                source.mean(axis=(0, 1), keepdims=True).reshape(1, -1),
                len(source_copy), axis=0,
            ),
            "source_copy_mean": source_copy,
            "source_copy_nearest": source[nearest],
        }
        for method in METHODS:
            alpha, _ = selected[method]
            weights = _weights(design, penalty, outer_train, outer_target, alpha)
            predictions[method] = _ridge_predictions(source, weights)[method]
        truth = tensor[outer_target]
        for method, prediction in predictions.items():
            alpha, score = selected.get(method, ("", ""))
            result_rows.append({
                "split": f"level2_loco_{target_name}",
                "target_context": target_name,
                "method": method,
                "selected_alpha": alpha,
                "selection_metric": selection_metric if alpha != "" else "",
                "inner_selection_score": score,
                **evaluate(truth, prediction, np.repeat(target_name, len(truth)), effect_threshold),
            })
        print(f"completed {len(result_rows) // 6}/{n_contexts}: {target_name}", flush=True)
    return result_rows, tuning_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--alphas", default="0.0001,0.001,0.01,0.1,1,10,100,1000")
    parser.add_argument("--effect-threshold", type=float, default=0.25)
    parser.add_argument("--selection-metric", default="systema_pearson_delta")
    parser.add_argument("--output", required=True)
    parser.add_argument("--tuning-output", required=True)
    args = parser.parse_args()
    dataset = load_dataset(args.input)
    results, tuning = fast_nested_balanced_loco(
        dataset,
        [float(value) for value in args.alphas.split(",") if value],
        args.effect_threshold,
        args.selection_metric,
    )
    write_csv(results, args.output)
    write_csv(tuning, args.tuning_output)
    print(f"saved {args.output} {args.tuning_output}")


if __name__ == "__main__":
    main()
