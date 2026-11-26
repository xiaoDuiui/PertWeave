"""Apply a frozen source-response manifold filter to strict joint OOD predictions.

The response manifold is fitted only from source-context responses of training
perturbations.  Held-out perturbation responses are excluded in every context.
The filter rank, shrinkage and protected-gene count are frozen from the Level-2
source-only experiment rather than selected on joint-OOD targets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from balanced_loco import balanced_tensor
from benchmark import _row_correlations, evaluate, load_dataset
from source_response_manifold_filter_loco import (
    fit_response_manifold,
    project_response,
    selective_filter,
)


METRICS = ("systema_pearson_delta", "pearson_delta", "rmse", "deg_auprc")


def prediction_protection_mask(prediction: np.ndarray, top_k: int) -> np.ndarray:
    mask = np.zeros_like(prediction, dtype=bool)
    if top_k <= 0:
        return mask
    keep = min(top_k, prediction.shape[1])
    indices = np.argpartition(
        np.abs(prediction), prediction.shape[1] - keep, axis=1
    )[:, -keep:]
    mask[np.arange(len(prediction))[:, None], indices] = True
    return mask


def score_cube(
    truth: np.ndarray,
    prediction: np.ndarray,
    contexts: np.ndarray,
    reference: np.ndarray,
) -> dict[str, object]:
    rows = []
    for index, context in enumerate(contexts):
        metric = evaluate(
                    truth[index],
                    prediction[index],
                    np.repeat(str(context), truth.shape[1]),
                    0.25,
                )
        metric["systema_pearson_delta"] = float(
            np.mean(
                _row_correlations(
                    truth[index] - reference[index][None, :],
                    prediction[index] - reference[index][None, :],
                )
            )
        )
        rows.append({"context": str(context), **metric})
    return {
        "macro": {
            metric: float(np.mean([row[metric] for row in rows])) for metric in METRICS
        },
        "by_context": rows,
    }


def run(args: argparse.Namespace) -> None:
    if args.output.exists() or args.predictions_output.exists():
        raise FileExistsError("candidate outputs are immutable; choose new paths")
    dataset = load_dataset(args.panel)
    panel_contexts, panel_perturbations, tensor = balanced_tensor(dataset)
    panel_contexts = np.asarray(panel_contexts, dtype=str)
    panel_lookup = {name: index for index, name in enumerate(panel_perturbations)}
    with np.load(args.descriptors, allow_pickle=False) as descriptor_data:
        descriptor_names = {
            str(value).upper() for value in descriptor_data["perturbations"]
        }

    with np.load(args.predictions, allow_pickle=False) as data:
        contexts = np.asarray(data["contexts"], dtype=str)
        test_perturbations = np.asarray(data["perturbations"], dtype=str)
        genes = np.asarray(data["genes"], dtype=str)
        truth = np.asarray(data["truth"], dtype=np.float64)
        contextual = np.asarray(data["contextual_mlp"], dtype=np.float64)
        contextual_by_seed = (
            np.asarray(data["contextual_mlp_by_seed"], dtype=np.float64)
            if "contextual_mlp_by_seed" in data.files
            else contextual[None, ...]
        )
    np.testing.assert_array_equal(contexts, panel_contexts)
    np.testing.assert_array_equal(genes, np.asarray(dataset.genes, dtype=str))
    test_set = set(test_perturbations.tolist())
    train_ids = np.asarray(
        [
            index for index, name in enumerate(panel_perturbations)
            if name not in test_set and name.upper() in descriptor_names
        ],
        dtype=int,
    )
    test_ids = np.asarray([panel_lookup[name] for name in test_perturbations], dtype=int)
    descriptor_ids = np.asarray(
        [
            index for index, name in enumerate(panel_perturbations)
            if name.upper() in descriptor_names
        ],
        dtype=int,
    )
    reference = tensor[:, descriptor_ids].mean(axis=1)
    np.testing.assert_allclose(truth, tensor[:, test_ids], atol=1e-6, rtol=0)

    filtered_by_seed = np.empty_like(contextual_by_seed)
    audit_rows = []
    for target_index, context in enumerate(contexts):
        source_indices = [index for index in range(len(contexts)) if index != target_index]
        rank = args.rpe1_rank if context == "RPE1" else args.default_rank
        source_training = tensor[source_indices][:, train_ids]
        mean, basis = fit_response_manifold(
            source_training,
            rank,
            args.seed + target_index,
        )
        for model_seed in range(len(contextual_by_seed)):
            current = contextual_by_seed[model_seed, target_index]
            projected = project_response(current, mean, basis)
            protected = prediction_protection_mask(current, args.protected_top_k)
            filtered_by_seed[model_seed, target_index] = selective_filter(
                current, projected, protected, args.shrinkage
            )
        audit_rows.append(
            {
                "target_context": str(context),
                "source_contexts": contexts[source_indices].tolist(),
                "response_rank": rank,
                "n_training_perturbations": int(len(train_ids)),
                "n_test_perturbations_excluded_from_manifold": int(len(test_ids)),
            }
        )

    filtered = filtered_by_seed.mean(axis=0)
    per_seed = []
    for model_seed in range(len(contextual_by_seed)):
        base_score = score_cube(
            truth, contextual_by_seed[model_seed], contexts, reference
        )
        filtered_score = score_cube(
            truth, filtered_by_seed[model_seed], contexts, reference
        )
        per_seed.append(
            {
                "model_seed_index": model_seed,
                "current": base_score["macro"],
                "filtered": filtered_score["macro"],
                "filtered_minus_current": {
                    metric: float(
                        filtered_score["macro"][metric] - base_score["macro"][metric]
                    )
                    for metric in METRICS
                },
            }
        )
    current_score = score_cube(truth, contextual, contexts, reference)
    filtered_score = score_cube(truth, filtered, contexts, reference)
    report = {
        "status": "frozen_source_response_manifold_joint_ood_complete",
        "ensemble": {
            "current": current_score,
            "filtered": filtered_score,
            "filtered_minus_current": {
                metric: float(
                    filtered_score["macro"][metric] - current_score["macro"][metric]
                )
                for metric in METRICS
            },
        },
        "per_seed": per_seed,
        "audit": audit_rows,
        "protocol": {
            "n_training_perturbations": int(len(train_ids)),
            "n_test_perturbations": int(len(test_ids)),
            "systema_reference_perturbations": int(len(descriptor_ids)),
            "test_perturbations_excluded_from_all_manifold_fits": True,
            "target_context_responses_used_for_filter_fitting_or_selection": False,
            "hyperparameters_frozen_from_observed_response_level2": True,
            "protected_gene_rule": "top absolute genes of the constructed target prediction",
            "default_rank": args.default_rank,
            "rpe1_rank": args.rpe1_rank,
            "protected_top_k": args.protected_top_k,
            "shrinkage": args.shrinkage,
        },
        "panel_sha256": hashlib.sha256(args.panel.read_bytes()).hexdigest(),
        "input_predictions_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
        "descriptors_sha256": hashlib.sha256(args.descriptors.read_bytes()).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(
        args.predictions_output,
        contexts=contexts,
        perturbations=test_perturbations,
        genes=genes,
        truth=truth.astype(np.float32),
        contextual_mlp=contextual.astype(np.float32),
        manifold_filtered=filtered.astype(np.float32),
        contextual_mlp_by_seed=contextual_by_seed.astype(np.float32),
        manifold_filtered_by_seed=filtered_by_seed.astype(np.float32),
    )
    print(json.dumps(report["ensemble"], indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--descriptors", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--predictions-output", required=True, type=Path)
    parser.add_argument("--default-rank", type=int, default=64)
    parser.add_argument("--rpe1-rank", type=int, default=32)
    parser.add_argument("--protected-top-k", type=int, default=20)
    parser.add_argument("--shrinkage", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=20261030)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
