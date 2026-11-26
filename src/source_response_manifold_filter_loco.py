"""Source-only response-manifold filtering after identifiable transport.

The anchored decomposition and low-rank departure transport are kept intact.
After the target response is assembled, a second source-only basis is fitted to
complete source response profiles (not target responses).  The transported
prediction is softly shrunk towards this shared response manifold.  Nested
leave-one-source-context-out validation selects both manifold rank and
shrinkage strength; zero shrinkage exactly recovers the current model.

This is a candidate experiment and never overwrites paper predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from balanced_loco import _control_design, balanced_tensor
from benchmark import evaluate, load_dataset
from cross_fitted_branch_calibration_loco import (
    anchored_transport_components,
    load_common,
    load_transport_selection,
)
from latent_gate import randomized_basis


def fit_response_manifold(
    source_responses: np.ndarray,
    rank: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(source_responses, dtype=np.float64).reshape(
        -1, source_responses.shape[-1]
    )
    mean = matrix.mean(axis=0)
    basis = randomized_basis(matrix - mean, rank, seed)
    return mean, basis


def project_response(
    prediction: np.ndarray,
    mean: np.ndarray,
    basis: np.ndarray,
) -> np.ndarray:
    centered = np.asarray(prediction, dtype=np.float64) - mean[None, :]
    return mean[None, :] + (centered @ basis.T) @ basis


def protected_response_mask(source_responses: np.ndarray, top_k: int) -> np.ndarray:
    """Protect source-supported strong genes separately for each perturbation."""
    n_perturbations = source_responses.shape[1]
    n_genes = source_responses.shape[2]
    mask = np.zeros((n_perturbations, n_genes), dtype=bool)
    if top_k <= 0:
        return mask
    keep = min(top_k, n_genes)
    strength = np.sqrt(np.mean(np.asarray(source_responses, dtype=np.float64) ** 2, axis=0))
    indices = np.argpartition(strength, n_genes - keep, axis=1)[:, -keep:]
    mask[np.arange(n_perturbations)[:, None], indices] = True
    return mask


def selective_filter(
    current: np.ndarray,
    projected: np.ndarray,
    protected: np.ndarray,
    shrinkage: float,
) -> np.ndarray:
    correction = np.asarray(projected, dtype=np.float64) - np.asarray(current, dtype=np.float64)
    correction = np.where(protected, 0.0, correction)
    return np.asarray(current, dtype=np.float64) + shrinkage * correction


def choose_candidate(
    rows: list[dict[str, object]],
    deg_tolerance: float,
) -> dict[str, object]:
    baseline_rows = [row for row in rows if float(row["shrinkage"]) == 0.0]
    if not baseline_rows:
        raise ValueError("candidate grid must include exact fallback")
    baseline_deg = max(float(row["deg_auprc"]) for row in baseline_rows)
    eligible = [
        row for row in rows
        if float(row["deg_auprc"]) >= baseline_deg - deg_tolerance
    ]
    return sorted(
        eligible,
        key=lambda row: (
            -float(row["systema"]),
            -float(row["pearson"]),
            float(row["rmse"]),
            float(row["shrinkage"]),
            int(row["response_rank"]),
        ),
    )[0]


def run(args: argparse.Namespace) -> None:
    if args.output.exists() or args.predictions.exists():
        raise FileExistsError("candidate outputs are immutable; choose new paths")
    dataset = load_dataset(args.panel)
    contexts, perturbations, tensor = balanced_tensor(dataset)
    context_index = {name: index for index, name in enumerate(contexts)}
    perturbation_index = {name.upper(): index for index, name in enumerate(perturbations)}
    common = load_common(args.common_perturbations)
    evaluation_ids = np.asarray([perturbation_index[name.upper()] for name in common])
    transport_selection = load_transport_selection(args.selection)

    current_cube = np.empty_like(tensor, dtype=np.float32)
    filtered_cube = np.empty_like(tensor, dtype=np.float32)
    decisions: list[dict[str, object]] = []

    for outer_number, target in enumerate(contexts):
        target_index = context_index[target]
        source_indices = [index for index in range(len(contexts)) if index != target_index]
        transport = transport_selection[target]
        transport_rank = int(transport["gene_rank"])
        rho = float(transport["rho"])

        inner_cache: list[dict[str, object]] = []
        for inner_number, inner_target in enumerate(source_indices):
            inner_sources = [index for index in source_indices if index != inner_target]
            inner_design, _ = _control_design(dataset, contexts, inner_sources)
            anchor, departure = anchored_transport_components(
                tensor,
                inner_design,
                inner_sources,
                inner_target,
                transport_rank,
                rho,
                args.seed + 1000 * outer_number + 100 * inner_number + transport_rank,
            )
            current = anchor + departure
            projections = {}
            for response_rank in args.response_ranks:
                mean, basis = fit_response_manifold(
                    tensor[inner_sources],
                    response_rank,
                    args.seed + 17000 * outer_number + 1000 * inner_number + response_rank,
                )
                projections[response_rank] = project_response(current, mean, basis)
            protection_masks = {
                top_k: protected_response_mask(tensor[inner_sources], top_k)
                for top_k in args.protected_top_k
            }
            inner_cache.append(
                {
                    "context": contexts[inner_target],
                    "truth": tensor[inner_target],
                    "current": current,
                    "projections": projections,
                    "protection_masks": protection_masks,
                }
            )

        candidates: list[dict[str, object]] = []
        for response_rank in args.response_ranks:
            for protected_top_k in args.protected_top_k:
                for shrinkage in args.shrinkages:
                    fold_metrics = []
                    for fold in inner_cache:
                        current = np.asarray(fold["current"])
                        projected = np.asarray(fold["projections"][response_rank])
                        protected = np.asarray(fold["protection_masks"][protected_top_k])
                        prediction = selective_filter(
                            current, projected, protected, shrinkage
                        )
                        fold_metrics.append(
                            evaluate(
                                np.asarray(fold["truth"]),
                                prediction,
                                np.repeat(str(fold["context"]), len(perturbations)),
                                0.25,
                            )
                        )
                    candidates.append(
                        {
                            "target_context": target,
                            "response_rank": response_rank,
                            "protected_top_k": protected_top_k,
                            "shrinkage": shrinkage,
                            "systema": float(np.mean([row["systema_pearson_delta"] for row in fold_metrics])),
                            "pearson": float(np.mean([row["pearson_delta"] for row in fold_metrics])),
                            "rmse": float(np.mean([row["rmse"] for row in fold_metrics])),
                            "deg_auprc": float(np.mean([row["deg_auprc"] for row in fold_metrics])),
                            "by_pseudo_context": [
                                {
                                    "context": str(fold["context"]),
                                    **metric,
                                }
                                for fold, metric in zip(inner_cache, fold_metrics)
                            ],
                        }
                    )
        selected = choose_candidate(candidates, args.deg_tolerance)

        outer_design, _ = _control_design(dataset, contexts, source_indices)
        outer_anchor, outer_departure = anchored_transport_components(
            tensor,
            outer_design,
            source_indices,
            target_index,
            transport_rank,
            rho,
            args.seed + 10000 + outer_number,
        )
        current = outer_anchor + outer_departure
        mean, basis = fit_response_manifold(
            tensor[source_indices],
            int(selected["response_rank"]),
            args.seed + 50000 + outer_number + int(selected["response_rank"]),
        )
        projected = project_response(current, mean, basis)
        protected = protected_response_mask(
            tensor[source_indices], int(selected["protected_top_k"])
        )
        final = selective_filter(
            current, projected, protected, float(selected["shrinkage"])
        )
        current_cube[target_index] = current.astype(np.float32)
        filtered_cube[target_index] = final.astype(np.float32)
        decisions.append({"selected": selected, "candidates": candidates})
        print(
            f"target={target} rank={selected['response_rank']} "
            f"protected={selected['protected_top_k']} shrinkage={selected['shrinkage']} "
            f"inner={selected['systema']:.6f}",
            flush=True,
        )

    metric_names = ("systema_pearson_delta", "pearson_delta", "rmse", "deg_auprc")
    by_context: list[dict[str, object]] = []
    for method, cube in (("current_transport", current_cube), ("manifold_filtered", filtered_cube)):
        for index, context in enumerate(contexts):
            by_context.append(
                {
                    "method": method,
                    "context": context,
                    **evaluate(
                        tensor[index, evaluation_ids],
                        cube[index, evaluation_ids],
                        np.repeat(context, len(evaluation_ids)),
                        0.25,
                    ),
                }
            )
    macro = {
        method: {
            metric: float(np.mean([row[metric] for row in by_context if row["method"] == method]))
            for metric in metric_names
        }
        for method in ("current_transport", "manifold_filtered")
    }
    report = {
        "status": "strict_source_only_response_manifold_filter_complete",
        "seed": args.seed,
        "macro": macro,
        "by_context": by_context,
        "decisions": decisions,
        "protocol": {
            "contexts": contexts,
            "n_fit_perturbations": len(perturbations),
            "n_evaluation_perturbations": len(evaluation_ids),
            "n_genes": int(tensor.shape[-1]),
            "selection": "nested leave-one-source-context-out",
            "target_responses_used_for_basis_fitting_or_selection": False,
            "zero_shrinkage_exactly_recovers_current_transport": True,
            "deg_auprc_inner_noninferiority_tolerance": args.deg_tolerance,
        },
        "panel_sha256": hashlib.sha256(args.panel.read_bytes()).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(
        args.predictions,
        contexts=np.asarray(contexts),
        perturbations=np.asarray(common),
        genes=np.asarray(dataset.genes),
        truth=tensor[:, evaluation_ids].astype(np.float32),
        current_transport=current_cube[:, evaluation_ids],
        manifold_filtered=filtered_cube[:, evaluation_ids],
    )
    print(json.dumps(macro, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--common-perturbations", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--response-ranks", default="8,16,32,64,128")
    parser.add_argument("--shrinkages", default="0,0.1,0.25,0.5")
    parser.add_argument("--protected-top-k", default="0")
    parser.add_argument("--deg-tolerance", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=20260924)
    args = parser.parse_args()
    args.response_ranks = [int(value) for value in args.response_ranks.split(",") if value]
    args.shrinkages = [float(value) for value in args.shrinkages.split(",") if value]
    args.protected_top_k = [int(value) for value in args.protected_top_k.split(",") if value]
    return args


if __name__ == "__main__":
    run(parse_args())
