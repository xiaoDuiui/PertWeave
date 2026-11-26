"""Strict joint-OOD feasibility gate for evidence-calibrated intervention priors.

The outer split withholds one context and one perturbation fold.  Responses of
the held-out perturbations are absent from every source context.  Prior-fusion
weights are learned from source-context, training-perturbation OOF predictions;
the target control profile is used only to weight pseudo-target contexts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from balanced_loco import balanced_tensor
from benchmark import evaluate, load_dataset
from depmap_response_aligned_loco import pca_coordinates


EPS = 1e-12
BIOLOGICAL = ("depmap", "scgpt", "comgcn")
ALL_PRIORS = BIOLOGICAL + ("shuffled_comgcn",)


def load_prior(path: Path) -> tuple[list[str], np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        if {"perturbations", "profiles"} <= set(data.files):
            names = data["perturbations"].astype(str)
            values = data["profiles"]
        elif {"gene_names", "embeddings"} <= set(data.files):
            names = data["gene_names"].astype(str)
            values = data["embeddings"]
        else:
            raise ValueError(f"unsupported prior archive: {path}")
    names = [name.upper() for name in names]
    values = np.asarray(values, dtype=np.float64)
    if len(names) != len(set(names)) or values.shape[0] != len(names):
        raise ValueError(f"invalid prior axis: {path}")
    return names, values


def aligned_priors(paths: dict[str, Path], perturbations: list[str], seed: int):
    output = {}
    covered = np.ones(len(perturbations), dtype=bool)
    loaded = {}
    for name, path in paths.items():
        names, values = load_prior(path)
        lookup = {gene: index for index, gene in enumerate(names)}
        loaded[name] = (lookup, values)
        covered &= np.asarray([gene.upper() in lookup for gene in perturbations])
    selected = np.flatnonzero(covered)
    selected_names = [perturbations[index] for index in selected]
    for name, (lookup, values) in loaded.items():
        output[name] = np.stack([values[lookup[gene.upper()]] for gene in selected_names])
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(selected_names))
    output["shuffled_comgcn"] = output["comgcn"][permutation]
    return selected, selected_names, output


def fold_id(name: str, folds: int, salt: str) -> int:
    digest = hashlib.sha256(f"{salt}:{name}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % folds


def ridge_prediction(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    rank: int,
    alpha: float,
    seed: int,
) -> np.ndarray:
    x_train, x_test = pca_coordinates(train_x, test_x, rank, seed)
    x_mean = x_train.mean(axis=0, keepdims=True)
    x_scale = x_train.std(axis=0, keepdims=True)
    x_scale[x_scale < 1e-8] = 1.0
    x_train = (x_train - x_mean) / x_scale
    x_test = (x_test - x_mean) / x_scale
    y_mean = train_y.mean(axis=0, keepdims=True)
    coefficients = np.linalg.solve(
        x_train.T @ x_train + alpha * np.eye(x_train.shape[1]),
        x_train.T @ (train_y - y_mean),
    )
    return (y_mean + x_test @ coefficients).astype(np.float32)


def oof_predictions(
    features: dict[str, np.ndarray],
    response_core: np.ndarray,
    train_indices: np.ndarray,
    names: list[str],
    inner_folds: int,
    rank: int,
    alpha: float,
    seed: int,
) -> dict[str, np.ndarray]:
    result = {
        modality: np.empty((len(train_indices), response_core.shape[1]), dtype=np.float32)
        for modality in ALL_PRIORS
    }
    position = {index: location for location, index in enumerate(train_indices)}
    assignments = np.asarray([fold_id(names[index], inner_folds, "inner") for index in train_indices])
    for fold in range(inner_folds):
        validation = train_indices[assignments == fold]
        fitting = train_indices[assignments != fold]
        if len(validation) == 0:
            continue
        locations = [position[index] for index in validation]
        for offset, modality in enumerate(ALL_PRIORS):
            result[modality][locations] = ridge_prediction(
                features[modality][fitting], response_core[fitting], features[modality][validation],
                rank, alpha, seed + 100 * fold + offset,
            )
    return result


def context_weights(controls: np.ndarray, target: int, sources: list[int], temperature: float):
    similarities = np.asarray([np.corrcoef(controls[target], controls[index])[0, 1] for index in sources])
    scaled = (similarities - similarities.max()) / temperature
    weights = np.exp(scaled)
    return weights / weights.sum(), similarities


def simplex_stack(predictions: list[np.ndarray], truth: np.ndarray, sample_weights: np.ndarray, ridge: float):
    # Aggregate normal equations without materializing a gene-by-condition design matrix.
    count = len(predictions)
    gram = np.empty((count, count), dtype=np.float64)
    rhs = np.empty(count, dtype=np.float64)
    for left in range(count):
        weighted_left = predictions[left] * sample_weights[:, None]
        rhs[left] = np.sum(weighted_left * truth)
        for right in range(count):
            gram[left, right] = np.sum(weighted_left * predictions[right])
    scale = max(float(np.trace(gram)) / count, EPS)
    raw = np.linalg.solve(gram + ridge * scale * np.eye(count), rhs)
    clipped = np.maximum(raw, 0.0)
    if clipped.sum() <= EPS:
        return np.full(count, 1.0 / count)
    return clipped / clipped.sum()


def simplex_candidates(count: int, denominator: int) -> np.ndarray:
    """Deterministic simplex grid; small because there are only 3--4 priors."""
    rows = []

    def visit(prefix, remaining, slots):
        if slots == 1:
            rows.append(prefix + [remaining])
            return
        for value in range(remaining + 1):
            visit(prefix + [value], remaining - value, slots - 1)

    visit([], denominator, count)
    return np.asarray(rows, dtype=np.float64) / denominator


def systema_stack(
    predictions: list[np.ndarray],
    truths_by_context: np.ndarray,
    domain_weights: np.ndarray,
    denominator: int,
) -> tuple[np.ndarray, float]:
    """Select simplex weights by domain-weighted source-only Systema."""
    n_contexts, n_conditions, n_genes = truths_by_context.shape
    n_models = len(predictions)
    linear = np.empty((n_contexts, n_conditions, n_models), dtype=np.float64)
    quadratic = np.empty((n_contexts, n_conditions, n_models, n_models), dtype=np.float64)
    truth_norm = np.empty((n_contexts, n_conditions), dtype=np.float64)
    for context in range(n_contexts):
        reference = truths_by_context[context].mean(axis=0, keepdims=True)
        truth = truths_by_context[context] - reference
        truth -= truth.mean(axis=1, keepdims=True)
        centered_predictions = []
        for prediction in predictions:
            value = prediction - reference
            value = value - value.mean(axis=1, keepdims=True)
            centered_predictions.append(value)
        truth_norm[context] = np.linalg.norm(truth, axis=1)
        for left in range(n_models):
            linear[context, :, left] = np.sum(truth * centered_predictions[left], axis=1)
            for right in range(n_models):
                quadratic[context, :, left, right] = np.sum(
                    centered_predictions[left] * centered_predictions[right], axis=1
                )
    candidates = simplex_candidates(n_models, denominator)
    numerator = np.einsum("ctm,wm->wct", linear, candidates)
    predicted_squared_norm = np.einsum("wm,ctmn,wn->wct", candidates, quadratic, candidates)
    correlation = numerator / np.maximum(
        truth_norm[None, :, :] * np.sqrt(np.maximum(predicted_squared_norm, 0.0)), EPS
    )
    scores = np.sum(correlation.mean(axis=2) * domain_weights[None, :], axis=1)
    best = int(np.argmax(scores))
    return candidates[best], float(scores[best])


def run(args):
    dataset = load_dataset(args.panel)
    contexts, perturbations, full_tensor = balanced_tensor(dataset)
    selected, names, features = aligned_priors(
        {"depmap": args.depmap, "scgpt": args.scgpt, "comgcn": args.comgcn},
        perturbations, args.seed,
    )
    tensor = full_tensor[:, selected]
    controls_by_name = {str(name): dataset.controls[index] for index, name in enumerate(dataset.control_contexts)}
    controls = np.stack([controls_by_name[name] for name in contexts])
    assignments = np.asarray([fold_id(name, args.folds, "outer") for name in names])
    rows, weight_rows = [], []
    prediction_cache = []
    for target in range(len(contexts)):
        sources = [index for index in range(len(contexts)) if index != target]
        domain_weights, similarities = context_weights(controls, target, sources, args.domain_temperature)
        for fold in range(args.folds):
            test = np.flatnonzero(assignments == fold)
            train = np.flatnonzero(assignments != fold)
            source_core = tensor[sources].mean(axis=0)
            oof = oof_predictions(
                features, source_core, train, names, args.inner_folds, args.rank,
                args.alpha, args.seed + 10000 * target + 1000 * fold,
            )
            pseudo_truth = tensor[sources][:, train].reshape(-1, tensor.shape[-1])
            repeated = {
                modality: np.tile(oof[modality][None, :, :], (len(sources), 1, 1)).reshape(-1, tensor.shape[-1])
                for modality in ALL_PRIORS
            }
            sample_weights = np.repeat(domain_weights, len(train))
            bio_weights = simplex_stack(
                [repeated[name] for name in BIOLOGICAL], pseudo_truth, sample_weights, args.stack_ridge,
            )
            robust_weights = simplex_stack(
                [repeated[name] for name in ALL_PRIORS], pseudo_truth, sample_weights, args.stack_ridge,
            )
            systema_weights, source_systema = systema_stack(
                [oof[name] for name in BIOLOGICAL], tensor[sources][:, train],
                domain_weights, args.systema_grid_denominator,
            )
            robust_systema_weights, robust_source_systema = systema_stack(
                [oof[name] for name in ALL_PRIORS], tensor[sources][:, train],
                domain_weights, args.robust_grid_denominator,
            )
            final = {}
            for offset, modality in enumerate(ALL_PRIORS):
                final[modality] = ridge_prediction(
                    features[modality][train], source_core[train], features[modality][test],
                    args.rank, args.alpha, args.seed + 10000 * target + 1000 * fold + offset,
                )
            final["null_train_mean"] = np.repeat(source_core[train].mean(axis=0, keepdims=True), len(test), axis=0)
            final["equal_biological"] = np.mean([final[name] for name in BIOLOGICAL], axis=0)
            final["evidence_domain_fusion"] = sum(weight * final[name] for weight, name in zip(bio_weights, BIOLOGICAL))
            final["robust_fusion_with_wrong_prior"] = sum(weight * final[name] for weight, name in zip(robust_weights, ALL_PRIORS))
            final["systema_evidence_domain_fusion"] = sum(weight * final[name] for weight, name in zip(systema_weights, BIOLOGICAL))
            final["systema_robust_with_wrong_prior"] = sum(weight * final[name] for weight, name in zip(robust_systema_weights, ALL_PRIORS))
            truth = tensor[target, test]
            for method, prediction in final.items():
                rows.append({
                    "target_context": contexts[target], "outer_fold": fold, "method": method,
                    "n_train_perturbations": len(train), "n_test_perturbations": len(test),
                    **evaluate(truth, prediction, np.repeat(contexts[target], len(test)), args.effect_threshold),
                })
            weight_rows.append({
                "target_context": contexts[target], "outer_fold": fold,
                "source_contexts": [contexts[index] for index in sources],
                "source_control_correlations": similarities.tolist(),
                "source_domain_weights": domain_weights.tolist(),
                "biological_weights": dict(zip(BIOLOGICAL, bio_weights.tolist())),
                "robust_weights": dict(zip(ALL_PRIORS, robust_weights.tolist())),
                "systema_source_score": source_systema,
                "systema_biological_weights": dict(zip(BIOLOGICAL, systema_weights.tolist())),
                "robust_systema_source_score": robust_source_systema,
                "systema_robust_weights": dict(zip(ALL_PRIORS, robust_systema_weights.tolist())),
            })
            prediction_cache.append({"target": target, "fold": fold, "test": test, "truth": truth, "predictions": final})
            print(contexts[target], fold, "weights", dict(zip(BIOLOGICAL, np.round(bio_weights, 3))), flush=True)

    methods = sorted({row["method"] for row in rows})
    metrics = ("rmse", "mae", "pearson_delta", "systema_pearson_delta", "deg_auprc", "direction_accuracy", "retrieval_pds")
    macro = {
        method: {metric: float(np.mean([row[metric] for row in rows if row["method"] == method])) for metric in metrics}
        for method in methods
    }
    best_single = max(BIOLOGICAL, key=lambda name: macro[name]["systema_pearson_delta"])
    dynamic = macro["systema_evidence_domain_fusion"]
    equal = macro["equal_biological"]
    wrong_weights = [row["systema_robust_weights"]["shuffled_comgcn"] for row in weight_rows]
    decision = {
        "best_single_prior": best_single,
        "dynamic_minus_best_single_systema": dynamic["systema_pearson_delta"] - macro[best_single]["systema_pearson_delta"],
        "dynamic_minus_equal_systema": dynamic["systema_pearson_delta"] - equal["systema_pearson_delta"],
        "mean_wrong_prior_weight": float(np.mean(wrong_weights)),
        "passes_first_gate": bool(
            dynamic["systema_pearson_delta"] > macro[best_single]["systema_pearson_delta"]
            and dynamic["systema_pearson_delta"] > equal["systema_pearson_delta"]
            and np.mean(wrong_weights) < 0.10
        ),
    }
    report = {
        "status": "strict_joint_ood_prior_feasibility",
        "n_total_perturbations": len(perturbations), "n_common_prior_perturbations": len(names),
        "contexts": contexts, "outer_folds": args.folds, "rank": args.rank, "alpha": args.alpha,
        "leakage_contract": "Outer-test perturbation responses are excluded from every source context; fusion weights use source-context OOF predictions only; target response is evaluation-only.",
        "macro": macro, "decision": decision, "weights": weight_rows, "fold_rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(decision, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--depmap", type=Path, required=True)
    parser.add_argument("--scgpt", type=Path, required=True)
    parser.add_argument("--comgcn", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--domain-temperature", type=float, default=0.03)
    parser.add_argument("--stack-ridge", type=float, default=1e-3)
    parser.add_argument("--systema-grid-denominator", type=int, default=20)
    parser.add_argument("--robust-grid-denominator", type=int, default=10)
    parser.add_argument("--effect-threshold", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=20260926)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
