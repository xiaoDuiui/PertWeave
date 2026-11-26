"""Controlled component ablations for source-anchored response transport.

All hyperparameters are selected inside the three source contexts.  Target
perturbation responses are read only after selection.  The script fits every
ablation on the full balanced panel and reports metrics on a frozen matched
perturbation list, reproducing the main-table evaluation contract.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from balanced_loco import _control_design, balanced_tensor, predict_balanced
from benchmark import evaluate, load_dataset
from bilinear_interaction_loco import (
    EPS,
    _alphas,
    _score,
    descriptor_coordinates,
    fit_descriptor_smoother,
)
from external_functional_source_pilot import metadata_exclusions
from latent_gate import randomized_basis


VARIANTS = (
    "full",
    "no_anchor",
    "descriptor_smoothed",
    "shared_slope",
    "uncentered_departure",
    "gene_space",
    "fixed_lambda_1",
    "fixed_lambda_0.5",
)


def load_common(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    names = payload.get("common_perturbations")
    if not isinstance(names, list) or not names:
        raise ValueError("common-perturbation manifest is missing its ordered list")
    return [str(name) for name in names]


def prepare_descriptors(
    descriptor_path: Path,
    metadata_path: Path,
    perturbation_index: dict[str, int],
    ranks: list[int],
    seed: int,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    with np.load(descriptor_path, allow_pickle=False) as data:
        names = np.asarray(data["perturbations"], dtype=str)
        profiles = np.asarray(data["profiles"], dtype=np.float64)
        model_ids = np.asarray(data["depmap_model_ids"], dtype=str)
    keep, excluded, _ = metadata_exclusions(metadata_path, model_ids, "main")
    found = {hit for row in excluded for hit in row["matched_families"].split(",")}
    if not {"K562", "RPE1", "HEPG2", "JURKAT"} <= found:
        raise ValueError("not all target cell-line families were excluded")
    profiles = profiles[:, keep]
    matched = [
        (row, perturbation_index[name.upper()])
        for row, name in enumerate(names)
        if name.upper() in perturbation_index
    ]
    profile_rows, descriptor_indices = zip(*matched)
    profiles = profiles[np.asarray(profile_rows, dtype=int)]
    coordinates = {
        rank: descriptor_coordinates(profiles, rank, seed + rank) for rank in ranks
    }
    return np.asarray(descriptor_indices, dtype=int), coordinates


def branch_prediction(
    tensor: np.ndarray,
    context_design: np.ndarray,
    source_indices: list[int],
    target_index: int,
    descriptor_indices: np.ndarray,
    descriptors: np.ndarray,
    gene_rank: int,
    descriptor_alpha: float,
    rho: float,
    seed: int,
    variant: str,
) -> np.ndarray:
    """Return the response-transport branch before interpolation with Ridge."""
    source = tensor[source_indices]
    anchor = source.mean(axis=0)
    if variant == "uncentered_departure":
        departure = source.copy()
    else:
        departure = source - anchor[None, :, :]

    x_source = context_design[source_indices, 1:]
    x_target = context_design[target_index, 1:]

    if variant == "gene_space":
        # Direct modulation in the full gene coordinate space.
        slope = np.linalg.lstsq(
            x_source, departure.reshape(len(source_indices), -1), rcond=None
        )[0].reshape(x_source.shape[1], departure.shape[1], departure.shape[2])
        correction = np.einsum("d,dpg->pg", x_target, slope)
    else:
        basis = randomized_basis(
            departure.reshape(-1, departure.shape[-1]), gene_rank, seed
        )
        latent = departure @ basis.T
        slope = np.linalg.lstsq(
            x_source, latent.reshape(len(source_indices), -1), rcond=None
        )[0].reshape(x_source.shape[1], departure.shape[1], basis.shape[0])

        if variant == "shared_slope":
            shared = slope.mean(axis=1, keepdims=True)
            smoothed = np.repeat(shared, departure.shape[1], axis=1)
            correction_latent = np.einsum("d,dpr->pr", x_target, smoothed)
        elif variant == "descriptor_smoothed":
            matched_raw = np.transpose(slope[:, descriptor_indices, :], (1, 0, 2))
            matched_smooth = fit_descriptor_smoother(
                descriptors,
                matched_raw.reshape(len(descriptors), -1),
                descriptor_alpha,
            ).reshape(len(descriptors), x_source.shape[1], basis.shape[0])
            smoothed = np.zeros(
                (departure.shape[1], x_source.shape[1], basis.shape[0]),
                dtype=np.float64,
            )
            smoothed[descriptor_indices] = matched_smooth
            correction_latent = np.einsum("d,pdr->pr", x_target, smoothed)
        else:
            correction_latent = np.einsum("d,dpr->pr", x_target, slope)
        correction = correction_latent @ basis

    branch_anchor = np.zeros_like(anchor) if variant == "no_anchor" else anchor
    return branch_anchor + rho * correction


def aggregate(rows: list[dict[str, object]], metric: str) -> dict[str, float]:
    values = np.asarray([float(row[metric]) for row in rows], dtype=float)
    return {
        "mean": float(values.mean()),
        "sample_sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
    }


def run(args: argparse.Namespace) -> None:
    dataset = load_dataset(args.panel)
    contexts, perturbations, tensor = balanced_tensor(dataset)
    context_index = {name: index for index, name in enumerate(contexts)}
    perturbation_index = {name.upper(): index for index, name in enumerate(perturbations)}
    common_names = load_common(args.common_perturbations)
    common_indices = np.asarray([perturbation_index[name.upper()] for name in common_names])
    selected_alphas = _alphas(args.baselines)
    descriptor_indices, descriptor_cache = prepare_descriptors(
        args.descriptors,
        args.metadata,
        perturbation_index,
        args.descriptor_ranks,
        args.seed,
    )

    predictions = {
        variant: np.empty((len(contexts), len(perturbations), tensor.shape[-1]), dtype=np.float32)
        for variant in VARIANTS
    }
    selections: list[dict[str, object]] = []

    for outer_number, target in enumerate(contexts):
        target_idx = context_index[target]
        source_names = [name for name in contexts if name != target]
        source_indices = [context_index[name] for name in source_names]
        design, _ = _control_design(dataset, contexts, source_indices)
        alpha = selected_alphas[target]
        baseline = predict_balanced(dataset, target, source_names, alpha, alpha)[
            "balanced_per_perturbation_ridge"
        ]

        for variant in VARIANTS:
            candidates: list[dict[str, object]] = []
            fixed_blend = (
                [1.0]
                if variant == "fixed_lambda_1"
                else [0.5]
                if variant == "fixed_lambda_0.5"
                else args.blends
            )
            model_variant = "full" if variant.startswith("fixed_lambda") else variant
            gene_ranks = [args.gene_ranks[-1]] if model_variant == "gene_space" else args.gene_ranks
            descriptor_ranks = (
                [args.descriptor_ranks[-1]]
                if model_variant != "descriptor_smoothed"
                else args.descriptor_ranks
            )
            descriptor_alphas = (
                [args.descriptor_alphas[0]]
                if model_variant != "descriptor_smoothed"
                else args.descriptor_alphas
            )

            for gene_rank in gene_ranks:
                for descriptor_rank in descriptor_ranks:
                    for descriptor_alpha in descriptor_alphas:
                        for rho in args.rhos:
                            fold_cache = []
                            for inner_number, inner_target in enumerate(source_names):
                                inner_idx = context_index[inner_target]
                                inner_source = [idx for idx in source_indices if idx != inner_idx]
                                inner_design, _ = _control_design(dataset, contexts, inner_source)
                                branch = branch_prediction(
                                    tensor,
                                    inner_design,
                                    inner_source,
                                    inner_idx,
                                    descriptor_indices,
                                    descriptor_cache[descriptor_rank],
                                    gene_rank,
                                    descriptor_alpha,
                                    rho,
                                    args.seed + 1000 * outer_number + 100 * inner_number + gene_rank,
                                    model_variant,
                                )
                                ridge = predict_balanced(
                                    dataset,
                                    inner_target,
                                    [contexts[index] for index in inner_source],
                                    selected_alphas[target],
                                    selected_alphas[target],
                                )["balanced_per_perturbation_ridge"]
                                fold_cache.append((tensor[inner_idx], ridge, branch))
                            for blend in fixed_blend:
                                scores, errors = [], []
                                for truth, ridge, branch in fold_cache:
                                    estimate = ridge + blend * (branch - ridge)
                                    score, error = _score(truth, estimate)
                                    scores.append(score)
                                    errors.append(error)
                                candidates.append(
                                    {
                                        "variant": variant,
                                        "target_context": target,
                                        "gene_rank": gene_rank,
                                        "descriptor_rank": descriptor_rank,
                                        "descriptor_alpha": descriptor_alpha,
                                        "rho": rho,
                                        "blend": blend,
                                        "inner_systema": float(np.mean(scores)),
                                        "inner_rmse": float(np.mean(errors)),
                                    }
                                )
            selected = sorted(
                candidates,
                key=lambda row: (
                    -float(row["inner_systema"]),
                    float(row["inner_rmse"]),
                    int(row["gene_rank"]),
                    int(row["descriptor_rank"]),
                    float(row["blend"]),
                    float(row["rho"]),
                ),
            )[0]
            branch = branch_prediction(
                tensor,
                design,
                source_indices,
                target_idx,
                descriptor_indices,
                descriptor_cache[int(selected["descriptor_rank"])],
                int(selected["gene_rank"]),
                float(selected["descriptor_alpha"]),
                float(selected["rho"]),
                args.seed + 10000 + outer_number,
                model_variant,
            )
            estimate = baseline + float(selected["blend"]) * (branch - baseline)
            predictions[variant][target_idx] = estimate.astype(np.float32)
            selections.append(selected)
            print(
                f"seed={args.seed} target={target} variant={variant} "
                f"blend={selected['blend']} inner={selected['inner_systema']:.6f}",
                flush=True,
            )

    per_seed: dict[str, object] = {}
    metrics = ("systema_pearson_delta", "pearson_delta", "rmse", "deg_auprc")
    for variant, cube in predictions.items():
        context_rows = []
        for index, context in enumerate(contexts):
            context_rows.append(
                {
                    "context": context,
                    **evaluate(
                        tensor[index, common_indices],
                        cube[index, common_indices],
                        np.repeat(context, len(common_indices)),
                        0.25,
                    ),
                }
            )
        per_seed[variant] = {
            "macro": {
                metric: float(np.mean([row[metric] for row in context_rows]))
                for metric in metrics
            },
            "by_context": context_rows,
        }

    payload = {
        "status": "controlled_component_ablation_complete",
        "seed": args.seed,
        "protocol": {
            "contexts": contexts,
            "n_fit_perturbations": len(perturbations),
            "n_evaluation_perturbations": len(common_names),
            "n_genes": int(tensor.shape[-1]),
            "selection": "nested source-only LOCO",
            "target_responses_used_for_selection": False,
        },
        "definitions": {
            "gene_space": "modulation estimated in the full gene coordinate space rather than a learned low-rank basis",
            "uncentered_departure": "source response is passed to the departure regression without the zero-sum projection",
            "no_anchor": "the across-source mean is removed from the transport branch",
        },
        "results": per_seed,
        "selections": selections,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    np.savez_compressed(
        args.predictions,
        contexts=np.asarray(contexts),
        perturbations=np.asarray(perturbations),
        evaluation_perturbations=np.asarray(common_names),
        genes=np.asarray(dataset.genes),
        **{variant: cube for variant, cube in predictions.items()},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--descriptors", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--baselines", required=True, type=Path)
    parser.add_argument("--common-perturbations", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--gene-ranks", default="8,16")
    parser.add_argument("--descriptor-ranks", default="16,32")
    parser.add_argument("--descriptor-alphas", default="10,100")
    parser.add_argument("--rhos", default="0.25,0.5,1")
    parser.add_argument("--blends", default="0,0.25,0.5,1")
    parser.add_argument("--seed", type=int, default=20260924)
    args = parser.parse_args()
    args.gene_ranks = [int(value) for value in args.gene_ranks.split(",")]
    args.descriptor_ranks = [int(value) for value in args.descriptor_ranks.split(",")]
    args.descriptor_alphas = [float(value) for value in args.descriptor_alphas.split(",")]
    args.rhos = [float(value) for value in args.rhos.split(",")]
    args.blends = [float(value) for value in args.blends.split(",")]
    run(args)


if __name__ == "__main__":
    main()
