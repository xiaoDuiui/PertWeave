"""Fast prior-required joint OOD audit on the Feng multi-context panel.

Each outer fold removes every clone from one donor and a shared subset of
perturbations from all remaining source contexts.  DepMap descriptors construct
source-specific responses for those response-unseen perturbations; target
controls then transport the completed response stack to the held-out donor.
The script is a computationally cheap Ridge feasibility gate before launching
the paper-matched MLP completion model.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from balanced_loco import balanced_tensor
from benchmark import _average_precision, load_dataset
from depmap_response_aligned_loco import pca_coordinates
from feng_donor_loco import donor_mapping
from innovation2_double_unseen_matched import (
    context_predict,
    response_ridge,
    row_correlations,
)
from innovation2_prior_feasibility import load_prior
from latent_gate import randomized_basis
from balanced_loco import _control_design


def condition_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    reference: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    systema_rows = row_correlations(truth - reference, prediction - reference)
    pearson_rows = row_correlations(truth, prediction)
    rmse_rows = np.sqrt(np.mean((truth - prediction) ** 2, axis=1))
    labels = np.abs(truth) >= threshold
    aps = np.asarray(
        [_average_precision(label, np.abs(score)) for label, score in zip(labels, prediction)]
    )
    return {
        "systema_rows": systema_rows,
        "pearson_rows": pearson_rows,
        "rmse_rows": rmse_rows,
        "deg_auprc_rows": aps,
        "systema": float(np.mean(systema_rows)),
        "pearson": float(np.mean(pearson_rows)),
        "rmse": float(np.sqrt(np.mean((truth - prediction) ** 2))),
        "deg_auprc": float(np.nanmean(aps)),
    }


def select_context_alpha_by_donor(
    dataset,
    contexts: list[str],
    tensor: np.ndarray,
    source_indices: list[int],
    donor_by_context: dict[str, str],
    train_perturbations: np.ndarray,
    alphas: list[float],
    transport_lambdas: list[float],
) -> tuple[float, float, list[dict[str, float]]]:
    source_donors = sorted({donor_by_context[contexts[index]] for index in source_indices})
    rows: list[dict[str, float]] = []
    for alpha in alphas:
        scores_by_lambda = {value: [] for value in transport_lambdas}
        for donor in source_donors:
            pseudo_targets = [
                index
                for index in source_indices
                if donor_by_context[contexts[index]] == donor
            ]
            inner_sources = [index for index in source_indices if index not in pseudo_targets]
            source_values = tensor[inner_sources][:, train_perturbations]
            source_mean = source_values.mean(axis=0)
            for pseudo_target in pseudo_targets:
                mapped = context_predict(
                    dataset,
                    contexts,
                    inner_sources,
                    pseudo_target,
                    source_values,
                    alpha,
                )
                truth = tensor[pseudo_target, train_perturbations]
                # Hyperparameter selection must not read held-out perturbation
                # responses, including through a reference mean.
                reference = tensor[pseudo_target, train_perturbations].mean(
                    axis=0, keepdims=True
                )
                for transport_lambda in transport_lambdas:
                    prediction = source_mean + transport_lambda * (mapped - source_mean)
                    scores_by_lambda[transport_lambda].append(
                        float(
                            np.mean(
                                row_correlations(
                                    truth - reference, prediction - reference
                                )
                            )
                        )
                    )
        for transport_lambda in transport_lambdas:
            rows.append(
                {
                    "alpha": float(alpha),
                    "transport_lambda": float(transport_lambda),
                    "systema": float(np.mean(scores_by_lambda[transport_lambda])),
                }
            )
    selected = sorted(
        rows,
        key=lambda row: (
            -row["systema"],
            row["transport_lambda"],
            row["alpha"],
        ),
    )[0]
    return selected["alpha"], selected["transport_lambda"], rows


def perturbation_block_bootstrap(
    differences: np.ndarray, repeats: int, seed: int
) -> dict[str, float | int]:
    # Shape: target contexts x held-out perturbations.  Perturbation identifiers
    # are resampled while every target context for the same identifier is retained.
    rng = np.random.default_rng(seed)
    n_perturbations = differences.shape[1]
    draws = np.empty(repeats, dtype=np.float64)
    for index in range(repeats):
        sampled = rng.integers(0, n_perturbations, size=n_perturbations)
        draws[index] = differences[:, sampled].mean()
    return {
        "mean_difference": float(differences.mean()),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "probability_positive": float(np.mean(draws > 0)),
        "n_perturbation_clusters": int(n_perturbations),
        "n_bootstrap": int(repeats),
    }


def prior_operator_prediction(
    dataset,
    contexts: list[str],
    tensor: np.ndarray,
    source_indices: list[int],
    target_index: int,
    train: np.ndarray,
    x_train: np.ndarray,
    x_test: np.ndarray,
    rank: int,
    anchor_alpha: float,
    operator_alpha: float,
    rho: float,
    seed: int,
) -> np.ndarray:
    """Predict an unseen perturbation's anchor and context operator from DepMap."""
    source_train = np.asarray(tensor[source_indices][:, train], dtype=np.float64)
    anchor_train = source_train.mean(axis=0)
    anchor_test = response_ridge(
        x_train, anchor_train, x_test, anchor_alpha
    )
    departure = source_train - anchor_train[None, :, :]
    basis = randomized_basis(
        departure.reshape(-1, departure.shape[-1]),
        min(rank, departure.shape[-1]),
        seed,
    )
    latent = departure @ basis.T
    design, _ = _control_design(dataset, contexts, source_indices)
    h_source = design[source_indices, 1:]
    h_target = design[target_index, 1:]
    observed_slopes = np.linalg.lstsq(
        h_source,
        latent.reshape(len(source_indices), -1),
        rcond=None,
    )[0].reshape(h_source.shape[1], len(train), basis.shape[0])
    observed_slopes = np.transpose(observed_slopes, (1, 0, 2))
    # Systematic context shifts are not perturbation identity.  The operator
    # prior is therefore trained on the perturbation-centred slope, leaving the
    # anchor predictor responsible for the common response component.
    observed_slopes = observed_slopes - observed_slopes.mean(axis=0, keepdims=True)
    predicted_slopes = response_ridge(
        x_train,
        observed_slopes.reshape(len(train), -1),
        x_test,
        operator_alpha,
    ).reshape(len(x_test), h_source.shape[1], basis.shape[0])
    latent_target = np.einsum("d,pdr->pr", h_target, predicted_slopes)
    return anchor_test + rho * (latent_target @ basis)


def run(args: argparse.Namespace) -> None:
    if args.output.exists() or args.rows.exists():
        raise FileExistsError("outputs are immutable; choose unused paths")
    dataset = load_dataset(args.panel)
    contexts, perturbations, full_tensor = balanced_tensor(dataset)
    donor_by_context = donor_mapping(args.metadata, contexts)
    donor_indices: dict[str, list[int]] = defaultdict(list)
    for index, context in enumerate(contexts):
        donor_indices[donor_by_context[context]].append(index)

    prior_names, prior_values = load_prior(args.depmap)
    prior_lookup = {str(name).upper(): index for index, name in enumerate(prior_names)}
    covered = np.asarray(
        [index for index, name in enumerate(perturbations) if name.upper() in prior_lookup]
    )
    covered_names = [perturbations[index] for index in covered]
    descriptors = np.stack([prior_values[prior_lookup[name.upper()]] for name in covered_names])
    tensor = full_tensor[:, covered]

    all_rows: list[dict[str, object]] = []
    split_summaries: list[dict[str, object]] = []
    for split_number, split_seed in enumerate(args.split_seeds):
        rng = np.random.default_rng(split_seed)
        order = rng.permutation(len(covered_names))
        n_test = int(round(args.holdout_fraction * len(order)))
        test = np.sort(order[:n_test])
        train = np.sort(order[n_test:])
        x_train, x_test = pca_coordinates(
            descriptors[train], descriptors[test], args.rank, split_seed
        )
        split_condition: dict[str, list[np.ndarray]] = defaultdict(list)
        split_rows: list[dict[str, object]] = []

        for outer_donor in sorted(donor_indices):
            targets = donor_indices[outer_donor]
            sources = [
                index for index in range(len(contexts)) if index not in targets
            ]
            context_alpha, transport_lambda, inner_scores = select_context_alpha_by_donor(
                dataset,
                contexts,
                tensor,
                sources,
                donor_by_context,
                train,
                args.context_alphas,
                args.transport_lambdas,
            )
            pooled = response_ridge(
                x_train,
                tensor[sources][:, train].mean(axis=0),
                x_test,
                args.ridge_alpha / len(sources),
            )
            source_predictions = np.asarray(
                [
                    response_ridge(
                        x_train,
                        tensor[source, train],
                        x_test,
                        args.ridge_alpha,
                    )
                    for source in sources
                ]
            )
            source_mean = source_predictions.mean(axis=0)

            for target in targets:
                contextual = context_predict(
                    dataset,
                    contexts,
                    sources,
                    target,
                    source_predictions,
                    context_alpha,
                )
                safe_contextual = source_mean + transport_lambda * (
                    contextual - source_mean
                )
                operator_prediction = prior_operator_prediction(
                    dataset,
                    contexts,
                    tensor,
                    sources,
                    target,
                    train,
                    x_train,
                    x_test,
                    args.operator_rank,
                    args.ridge_alpha / len(sources),
                    args.operator_alpha,
                    args.operator_rho,
                    args.seed + 100000 * split_number + target,
                )
                truth = tensor[target, test]
                reference = tensor[target].mean(axis=0, keepdims=True)
                predictions = {
                    "pooled_depmap_ridge": pooled,
                    "completed_source_mean": source_mean,
                    "full_context_mapped_depmap_ridge": contextual,
                    "safe_context_mapped_depmap_ridge": safe_contextual,
                    "prior_operator_decomposition": operator_prediction,
                }
                for method, prediction in predictions.items():
                    metric = condition_metrics(
                        truth, prediction, reference, args.effect_threshold
                    )
                    split_condition[method].append(metric["systema_rows"])
                    row = {
                        "split_seed": split_seed,
                        "target_donor": outer_donor,
                        "target_context": contexts[target],
                        "method": method,
                        "n_train_perturbations": len(train),
                        "n_test_perturbations": len(test),
                        "selected_context_alpha": context_alpha
                        if "context_mapped" in method
                        else "",
                        "selected_transport_lambda": transport_lambda
                        if "context_mapped" in method
                        else "",
                        "systema": metric["systema"],
                        "pearson": metric["pearson"],
                        "rmse": metric["rmse"],
                        "deg_auprc": metric["deg_auprc"],
                    }
                    split_rows.append(row)
                    all_rows.append(row)
            print(
                f"split={split_seed} donor={outer_donor} "
                f"targets={len(targets)} alpha={context_alpha} "
                f"lambda={transport_lambda}",
                flush=True,
            )

        macro = {
            method: {
                metric: float(
                    np.mean(
                        [row[metric] for row in split_rows if row["method"] == method]
                    )
                )
                for metric in ("systema", "pearson", "rmse", "deg_auprc")
            }
            for method in (
                "pooled_depmap_ridge",
                "completed_source_mean",
                "full_context_mapped_depmap_ridge",
                "safe_context_mapped_depmap_ridge",
                "prior_operator_decomposition",
            )
        }
        paired = {}
        for candidate in (
            "safe_context_mapped_depmap_ridge",
            "prior_operator_decomposition",
        ):
            candidate_rows = np.stack(split_condition[candidate])
            for comparator in ("pooled_depmap_ridge", "completed_source_mean"):
                difference = candidate_rows - np.stack(split_condition[comparator])
                paired[f"{candidate}_minus_{comparator}"] = perturbation_block_bootstrap(
                    difference,
                    args.bootstrap,
                    args.seed + 100 * split_number + len(paired),
                )
        split_summaries.append(
            {
                "split_seed": split_seed,
                "n_train": len(train),
                "n_test": len(test),
                "macro": macro,
                "paired_systema": paired,
            }
        )

    metric_directions = {"systema": 1, "pearson": 1, "rmse": -1, "deg_auprc": 1}
    aggregate = {}
    for candidate in (
        "safe_context_mapped_depmap_ridge",
        "prior_operator_decomposition",
    ):
        aggregate[candidate] = {}
        for comparator in ("pooled_depmap_ridge", "completed_source_mean"):
            aggregate[candidate][comparator] = {}
            for metric, direction in metric_directions.items():
                values = np.asarray(
                    [
                        split["macro"][candidate][metric]
                        - split["macro"][comparator][metric]
                        for split in split_summaries
                    ]
                )
                aggregate[candidate][comparator][metric] = {
                    "mean_delta": float(values.mean()),
                    "sd_delta": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "minimum": float(values.min()),
                    "maximum": float(values.max()),
                    "favorable_splits": int(np.sum(direction * values > 0)),
                    "n_splits": len(values),
                }
    report = {
        "status": "feng_prior_required_joint_ood_donor_holdout_complete",
        "information_contract": (
            "Every target donor clone is absent from context training; held-out "
            "perturbations are absent from all source responses; every evaluated "
            "perturbation has a DepMap descriptor; target responses are evaluation-only."
        ),
        "n_contexts": len(contexts),
        "n_donors": len(donor_indices),
        "n_panel_perturbations": len(perturbations),
        "n_depmap_covered_perturbations": len(covered_names),
        "split_seeds": args.split_seeds,
        "splits": split_summaries,
        "aggregate_mapped_minus_comparators": aggregate,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with args.rows.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    print(json.dumps(aggregate, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--depmap", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--holdout-fraction", type=float, default=0.30)
    parser.add_argument("--split-seeds", type=int, nargs="+", default=[42, 7, 19, 73, 101])
    parser.add_argument("--rank", type=int, default=50)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--context-alphas", type=float, nargs="+", default=[1e-4, 1e-2, 1.0, 100.0])
    parser.add_argument(
        "--transport-lambdas",
        type=float,
        nargs="+",
        default=[0.0, 0.25, 0.5, 0.75, 1.0],
    )
    parser.add_argument("--effect-threshold", type=float, default=0.25)
    parser.add_argument("--operator-rank", type=int, default=8)
    parser.add_argument("--operator-alpha", type=float, default=100.0)
    parser.add_argument("--operator-rho", type=float, default=0.25)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261031)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
