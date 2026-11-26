"""Efficient nested LOCO baselines for a balanced context-by-perturbation panel."""

from __future__ import annotations

import argparse

import numpy as np

from benchmark import EffectDataset, evaluate, load_dataset, validate_dataset, write_csv


EPS = 1e-12


def balanced_tensor(
    dataset: EffectDataset,
) -> tuple[list[str], list[str], np.ndarray]:
    contexts = sorted(np.unique(dataset.contexts).tolist())
    perturbations = sorted(np.unique(dataset.perturbations).tolist())
    tensor = np.empty((len(contexts), len(perturbations), dataset.effects.shape[1]))
    tensor.fill(np.nan)
    context_index = {name: index for index, name in enumerate(contexts)}
    perturbation_index = {name: index for index, name in enumerate(perturbations)}
    occupied = np.zeros((len(contexts), len(perturbations)), dtype=bool)
    for row, (context, perturbation) in enumerate(
        zip(dataset.contexts, dataset.perturbations)
    ):
        c = context_index[str(context)]
        p = perturbation_index[str(perturbation)]
        if occupied[c, p]:
            raise ValueError(f"duplicate condition {context}/{perturbation}")
        tensor[c, p] = dataset.effects[row]
        occupied[c, p] = True
    if not occupied.all():
        missing = int((~occupied).sum())
        raise ValueError(f"dataset is not balanced: {missing} conditions are missing")
    return contexts, perturbations, tensor


def _control_design(
    dataset: EffectDataset, contexts: list[str], train_indices: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    if dataset.controls is None or dataset.control_contexts is None:
        raise ValueError("balanced context baselines require control profiles")
    lookup = {
        str(context): np.asarray(dataset.controls[index], dtype=np.float64)
        for index, context in enumerate(dataset.control_contexts)
    }
    profiles = np.stack([lookup[context] for context in contexts])
    train = profiles[train_indices]
    mean = train.mean(axis=0, keepdims=True)
    centered = train - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    rank = max(1, min(len(train_indices) - 1, vt.shape[0]))
    coordinates = (profiles - mean) @ vt[:rank].T
    train_coordinates = coordinates[train_indices]
    scale = train_coordinates.std(axis=0, keepdims=True)
    scale[scale < EPS] = 1.0
    standardized = (coordinates - train_coordinates.mean(axis=0, keepdims=True)) / scale
    design = np.concatenate([np.ones((len(contexts), 1)), standardized], axis=1)
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    return design, penalty


def _ridge_map(
    design: np.ndarray,
    penalty: np.ndarray,
    train_indices: list[int],
    target_index: int,
    values: np.ndarray,
    alpha: float,
) -> np.ndarray:
    x_train = design[train_indices]
    coefficients = np.linalg.solve(
        x_train.T @ x_train + alpha * penalty,
        x_train.T @ values,
    )
    return design[target_index] @ coefficients


def predict_balanced(
    dataset: EffectDataset,
    target_context: str,
    train_contexts: list[str],
    alpha_additive: float,
    alpha_interaction: float,
    feature_context: str | None = None,
) -> dict[str, np.ndarray]:
    contexts, _, tensor = balanced_tensor(dataset)
    context_index = {name: index for index, name in enumerate(contexts)}
    target = context_index[target_context]
    feature = context_index[feature_context or target_context]
    train = [context_index[name] for name in train_contexts]
    if target in train:
        raise ValueError("target context cannot be in train_contexts")
    design, penalty = _control_design(dataset, contexts, train)

    source = tensor[train]
    source_copy = source.mean(axis=0)
    global_mean = source.mean(axis=(0, 1))
    context_means = source.mean(axis=1)
    target_context_mean = _ridge_map(
        design, penalty, train, feature, context_means, alpha_additive
    )
    additive = source_copy + target_context_mean - context_means.mean(axis=0)

    source_flat = source.reshape(len(train), -1)
    interaction = _ridge_map(
        design, penalty, train, feature, source_flat, alpha_interaction
    ).reshape(source.shape[1], source.shape[2])

    control_lookup = {
        str(context): np.asarray(dataset.controls[index], dtype=np.float64)
        for index, context in enumerate(dataset.control_contexts)
    }
    target_control = control_lookup[feature_context or target_context]
    similarities = {}
    for context in train_contexts:
        source_control = control_lookup[context]
        similarities[context] = float(np.corrcoef(target_control, source_control)[0, 1])
    nearest_index = train_contexts.index(max(similarities, key=similarities.get))

    return {
        "zero": np.zeros_like(source_copy),
        "train_mean": np.repeat(global_mean[None, :], source_copy.shape[0], axis=0),
        "source_copy_mean": source_copy,
        "source_copy_nearest": source[nearest_index],
        "balanced_additive_ridge": additive,
        "balanced_per_perturbation_ridge": interaction,
    }


def _select_alpha(
    dataset: EffectDataset,
    source_contexts: list[str],
    alphas: list[float],
    method: str,
    effect_threshold: float,
    selection_metric: str,
) -> tuple[float, float, list[dict[str, object]]]:
    if selection_metric not in {"systema_pearson_delta", "pearson_delta"}:
        raise ValueError(
            "efficient inner selection supports systema_pearson_delta or pearson_delta"
        )
    contexts, _, tensor = balanced_tensor(dataset)
    context_index = {name: index for index, name in enumerate(contexts)}
    rows = []
    for alpha in alphas:
        fold_metrics = []
        for inner_target in source_contexts:
            inner_train = [name for name in source_contexts if name != inner_target]
            predictions = predict_balanced(
                dataset,
                inner_target,
                inner_train,
                alpha_additive=alpha,
                alpha_interaction=alpha,
            )
            truth = tensor[context_index[inner_target]]
            prediction = predictions[method]
            residual = truth - prediction
            if selection_metric == "systema_pearson_delta":
                reference = truth.mean(axis=0, keepdims=True)
                left = truth - reference
                right = prediction - reference
            else:
                left = truth
                right = prediction
            left = left - left.mean(axis=1, keepdims=True)
            right = right - right.mean(axis=1, keepdims=True)
            denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
            correlation = np.sum(left * right, axis=1) / np.maximum(denominator, EPS)
            fold_metrics.append(
                {
                    "rmse": float(np.sqrt(np.mean(residual * residual))),
                    selection_metric: float(np.mean(correlation)),
                }
            )
        mean_metrics = {
            key: float(np.mean([metrics[key] for metrics in fold_metrics]))
            for key in fold_metrics[0]
        }
        rows.append({"method": method, "alpha": alpha, **mean_metrics})
    selected = sorted(
        rows,
        key=lambda row: (
            -float(row[selection_metric]),
            float(row["rmse"]),
            float(row["alpha"]),
        ),
    )[0]
    return float(selected["alpha"]), float(selected[selection_metric]), rows


def nested_balanced_loco(
    dataset: EffectDataset,
    alphas: list[float],
    effect_threshold: float = 0.25,
    selection_metric: str = "systema_pearson_delta",
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    validate_dataset(dataset)
    contexts, _, tensor = balanced_tensor(dataset)
    result_rows = []
    tuning_rows = []
    for target in contexts:
        source_contexts = [context for context in contexts if context != target]
        selected = {}
        for method in ("balanced_additive_ridge", "balanced_per_perturbation_ridge"):
            alpha, score, rows = _select_alpha(
                dataset,
                source_contexts,
                alphas,
                method,
                effect_threshold,
                selection_metric,
            )
            selected[method] = (alpha, score)
            for row in rows:
                tuning_rows.append({"outer_target_context": target, **row})
        predictions = predict_balanced(
            dataset,
            target,
            source_contexts,
            alpha_additive=selected["balanced_additive_ridge"][0],
            alpha_interaction=selected["balanced_per_perturbation_ridge"][0],
        )
        truth = tensor[contexts.index(target)]
        for method, prediction in predictions.items():
            alpha, score = selected.get(method, ("", ""))
            result_rows.append(
                {
                    "split": f"level2_loco_{target}",
                    "target_context": target,
                    "method": method,
                    "selected_alpha": alpha,
                    "selection_metric": selection_metric if alpha != "" else "",
                    "inner_selection_score": score,
                    **evaluate(
                        truth,
                        prediction,
                        np.repeat(target, len(truth)),
                        effect_threshold,
                    ),
                }
            )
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
    results, tuning = nested_balanced_loco(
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
