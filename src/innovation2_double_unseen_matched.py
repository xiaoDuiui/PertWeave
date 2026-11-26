"""Paper-matched 30% double-unseen Ridge comparison for innovation 2.

Implements the Molina--Zhang three-source DepMap PCA50 Ridge baseline and an
otherwise matched context-coordinate extension.  Held-out perturbations are
removed from every source context before fitting.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from balanced_loco import _control_design, _ridge_map, balanced_tensor
from benchmark import load_dataset
from depmap_response_aligned_loco import pca_coordinates
from innovation2_prior_feasibility import load_prior


EPS = 1e-12


def row_correlations(left, right):
    left = left - left.mean(axis=1, keepdims=True)
    right = right - right.mean(axis=1, keepdims=True)
    return np.sum(left * right, axis=1) / np.maximum(
        np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1), EPS
    )


def metrics(truth, prediction, reference):
    correlation = row_correlations(truth - reference, prediction - reference)
    standard = row_correlations(truth, prediction)
    residual = truth - prediction
    return {
        "perturbed_reference_pearson": float(correlation.mean()),
        "standard_pearson": float(standard.mean()),
        "rmse": float(np.sqrt(np.mean(residual * residual))),
        "condition_perturbed_reference": correlation,
    }


def response_ridge(x_train, y_train, x_test, alpha):
    x_mean = x_train.mean(axis=0, keepdims=True)
    y_mean = y_train.mean(axis=0, keepdims=True)
    centered = x_train - x_mean
    coef = np.linalg.solve(
        centered.T @ centered + alpha * np.eye(centered.shape[1]),
        centered.T @ (y_train - y_mean),
    )
    return y_mean + (x_test - x_mean) @ coef


def relu_features(x_train, x_test, width, seed):
    mean = x_train.mean(axis=0, keepdims=True)
    scale = x_train.std(axis=0, keepdims=True)
    scale[scale < 1e-8] = 1.0
    train = (x_train - mean) / scale
    test = (x_test - mean) / scale
    rng = np.random.default_rng(seed)
    weights = rng.normal(size=(train.shape[1], width)) / np.sqrt(train.shape[1])
    bias = rng.normal(scale=0.25, size=(1, width))
    train_hidden = np.maximum(train @ weights + bias, 0.0) / np.sqrt(width)
    test_hidden = np.maximum(test @ weights + bias, 0.0) / np.sqrt(width)
    return np.concatenate([train, train_hidden], axis=1), np.concatenate([test, test_hidden], axis=1)


def context_predict(dataset, contexts, source_indices, target, values, alpha):
    design, penalty = _control_design(dataset, contexts, source_indices)
    return _ridge_map(
        design, penalty, source_indices, target, values.reshape(len(source_indices), -1), alpha
    ).reshape(values.shape[1:])


def select_context_alpha(dataset, contexts, tensor, sources, train, alphas):
    scores = {}
    for alpha in alphas:
        fold_scores = []
        for pseudo in sources:
            inner = [index for index in sources if index != pseudo]
            prediction = context_predict(dataset, contexts, inner, pseudo, tensor[inner][:, train], alpha)
            truth = tensor[pseudo, train]
            reference = truth.mean(axis=0, keepdims=True)
            fold_scores.append(row_correlations(truth - reference, prediction - reference).mean())
        scores[alpha] = float(np.mean(fold_scores))
    selected = sorted(alphas, key=lambda value: (-scores[value], value))[0]
    return selected, scores


def bootstrap(differences, seed, repeats):
    rng = np.random.default_rng(seed)
    values = np.empty(repeats)
    for index in range(repeats):
        draw = rng.integers(0, len(differences), len(differences))
        values[index] = differences[draw].mean()
    return {
        "mean": float(differences.mean()),
        "ci_low": float(np.quantile(values, 0.025)),
        "ci_high": float(np.quantile(values, 0.975)),
        "repeats": repeats,
    }


def run(args):
    dataset = load_dataset(args.panel)
    contexts, perturbations, full_tensor = balanced_tensor(dataset)
    prior_names, prior_values = load_prior(args.depmap)
    lookup = {name: index for index, name in enumerate(prior_names)}
    selected = np.asarray([index for index, name in enumerate(perturbations) if name.upper() in lookup])
    names = [perturbations[index] for index in selected]
    descriptors = np.stack([prior_values[lookup[name.upper()]] for name in names])
    tensor = full_tensor[:, selected]

    # A single matched 30% perturbation split, shared across all targets and models.
    rng = np.random.default_rng(args.split_seed)
    permutation = rng.permutation(len(names))
    n_test = int(round(args.holdout_fraction * len(names)))
    test = np.sort(permutation[:n_test])
    train = np.sort(permutation[n_test:])
    x_train, x_test = pca_coordinates(descriptors[train], descriptors[test], args.rank, args.pca_seed)
    nonlinear_designs = [
        relu_features(x_train, x_test, args.random_feature_width, args.seed + index)
        for index in range(args.random_feature_seeds)
    ] if args.random_feature_width > 0 else []

    rows, predictions, paired, swap_paired = [], {}, [], []
    for target in range(len(contexts)):
        sources = [index for index in range(len(contexts)) if index != target]
        # Repeated-source Ridge is exactly a source-mean regression with alpha/K.
        pooled = response_ridge(x_train, tensor[sources][:, train].mean(axis=0), x_test, args.ridge_alpha / len(sources))
        source_predictions = np.asarray([
            response_ridge(x_train, tensor[source, train], x_test, args.ridge_alpha)
            for source in sources
        ])
        context_alpha, inner_scores = select_context_alpha(
            dataset, contexts, tensor, sources, train, args.context_alphas
        )
        contextual = context_predict(dataset, contexts, sources, target, source_predictions, context_alpha)
        wrong_contextual = np.mean([
            context_predict(dataset, contexts, sources, wrong_target, source_predictions, context_alpha)
            for wrong_target in sources
        ], axis=0)
        truth = tensor[target, test]
        # The paper uses the observed target perturbation centroid as evaluation-only reference.
        reference = tensor[target].mean(axis=0, keepdims=True)
        target_predictions = {
            "pooled_depmap_ridge": pooled,
            "context_mapped_depmap_ridge": contextual,
            "wrong_context_mean_mapping": wrong_contextual,
        }
        if nonlinear_designs:
            nonlinear_pooled, nonlinear_contextual = [], []
            for nonlinear_train, nonlinear_test in nonlinear_designs:
                nonlinear_pooled.append(
                    response_ridge(nonlinear_train, tensor[sources][:, train].mean(axis=0), nonlinear_test, args.nonlinear_alpha / len(sources))
                )
                nonlinear_source = np.asarray([
                    response_ridge(nonlinear_train, tensor[source, train], nonlinear_test, args.nonlinear_alpha)
                    for source in sources
                ])
                nonlinear_contextual.append(
                    context_predict(dataset, contexts, sources, target, nonlinear_source, context_alpha)
                )
            target_predictions["pooled_fixed_nonlinear"] = np.mean(nonlinear_pooled, axis=0)
            target_predictions["context_mapped_fixed_nonlinear"] = np.mean(nonlinear_contextual, axis=0)
        predictions[contexts[target]] = target_predictions
        target_metrics = {}
        for method, prediction in target_predictions.items():
            result = metrics(truth, prediction, reference)
            condition = result.pop("condition_perturbed_reference")
            target_metrics[method] = condition
            rows.append({
                "target_context": contexts[target], "method": method,
                "n_train_perturbations": len(train), "n_test_perturbations": len(test),
                "pca_rank": args.rank, "ridge_alpha": args.ridge_alpha,
                "selected_context_alpha": context_alpha if method.startswith("context") else None,
                **result,
            })
        paired.append(target_metrics["context_mapped_depmap_ridge"] - target_metrics["pooled_depmap_ridge"])
        swap_paired.append(target_metrics["context_mapped_depmap_ridge"] - target_metrics["wrong_context_mean_mapping"])
        print(contexts[target], "alpha", context_alpha,
              "pooled", float(target_metrics["pooled_depmap_ridge"].mean()),
              "contextual", float(target_metrics["context_mapped_depmap_ridge"].mean()),
              "wrong", float(target_metrics["wrong_context_mean_mapping"].mean()), flush=True)

    macro = {}
    methods = list(predictions[contexts[0]])
    for method in methods:
        current = [row for row in rows if row["method"] == method]
        macro[method] = {
            metric: float(np.mean([row[metric] for row in current]))
            for metric in ("perturbed_reference_pearson", "standard_pearson", "rmse")
        }
    paired_result = bootstrap(np.concatenate(paired), args.seed, args.bootstrap_repeats)
    swap_result = bootstrap(np.concatenate(swap_paired), args.seed + 1, args.bootstrap_repeats)
    report = {
        "status": "paper_matched_double_unseen_30pct",
        "paper_protocol": {
            "holdout_fraction": args.holdout_fraction, "split_seed": args.split_seed,
            "pca_rank": args.rank, "ridge_alpha": args.ridge_alpha,
            "evaluation_reference": "observed full target perturbation centroid; evaluation only",
        },
        "n_depmap_covered_perturbations": len(names), "n_train": len(train), "n_test": len(test),
        "heldout_perturbations": [names[index] for index in test],
        "leakage_contract": "Held-out perturbation responses are removed from every source context; target responses are evaluation-only; context alpha is selected by source-context LOCO using training perturbations.",
        "rows": rows, "macro": macro,
        "paired_condition_bootstrap": paired_result,
        "correct_vs_wrong_context_bootstrap": swap_result,
        "decision": {
            "context_mapping_improves_macro": macro["context_mapped_depmap_ridge"]["perturbed_reference_pearson"] > macro["pooled_depmap_ridge"]["perturbed_reference_pearson"],
            "bootstrap_ci_low_positive": paired_result["ci_low"] > 0,
            "correct_context_beats_wrong_context": swap_result["ci_low"] > 0,
            "improved_contexts": sum(
                row["perturbed_reference_pearson"] > next(other["perturbed_reference_pearson"] for other in rows if other["target_context"] == row["target_context"] and other["method"] == "pooled_depmap_ridge")
                for row in rows if row["method"] == "context_mapped_depmap_ridge"
            ),
            "best_method": max(macro, key=lambda name: macro[name]["perturbed_reference_pearson"]),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(
        args.predictions, contexts=np.asarray(contexts), perturbations=np.asarray([names[index] for index in test]),
        genes=np.asarray(dataset.genes), truth=np.asarray([tensor[index, test] for index in range(len(contexts))], dtype=np.float32),
        pooled=np.asarray([predictions[name]["pooled_depmap_ridge"] for name in contexts], dtype=np.float32),
        contextual=np.asarray([predictions[name]["context_mapped_depmap_ridge"] for name in contexts], dtype=np.float32),
        wrong_context=np.asarray([predictions[name]["wrong_context_mean_mapping"] for name in contexts], dtype=np.float32),
        **({
            "pooled_nonlinear": np.asarray([predictions[name]["pooled_fixed_nonlinear"] for name in contexts], dtype=np.float32),
            "contextual_nonlinear": np.asarray([predictions[name]["context_mapped_fixed_nonlinear"] for name in contexts], dtype=np.float32),
        } if nonlinear_designs else {}),
    )
    print(json.dumps(report["decision"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--depmap", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--holdout-fraction", type=float, default=0.30)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--pca-seed", type=int, default=42)
    parser.add_argument("--rank", type=int, default=50)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--context-alphas", type=lambda value: [float(item) for item in value.split(",")], default=[0.0001, 0.01, 1.0, 100.0])
    parser.add_argument("--bootstrap-repeats", type=int, default=10000)
    parser.add_argument("--random-feature-width", type=int, default=0)
    parser.add_argument("--random-feature-seeds", type=int, default=3)
    parser.add_argument("--nonlinear-alpha", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=20260926)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
