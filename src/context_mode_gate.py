"""Context-mode low-rank response modulation for strict Level 2 LOCO.

For source responses Y[c, i, g], the source mean U[i, g] is the transferable
program.  The centered residual is factorized only along its context mode:

    Y[c, i, g] - U[i, g] = sum_r A[c, r] L[r, i, g].

The joint loading L is intervention-conditioned (it indexes both intervention
and gene), while the held-out context score A[target] is predicted solely from
control-expression features.  A bounded centered gate then converts the raw
low-rank prediction into U * G without changing the source-average gate.
"""

from __future__ import annotations

import argparse

import numpy as np

from balanced_loco import (
    _control_design,
    _ridge_map,
    balanced_tensor,
    predict_balanced,
)
from benchmark import evaluate, load_dataset, write_csv
from constrained_gate import gated_prediction
from latent_gate import _row_correlations


def context_mode_prediction(
    dataset,
    target_context: str,
    train_contexts: list[str],
    rank: int,
    alpha: float,
    feature_context: str | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Predict one held-out response using a shared context-mode factorization."""
    contexts, _, tensor = balanced_tensor(dataset)
    context_index = {name: index for index, name in enumerate(contexts)}
    target_index = context_index[target_context]
    feature_index = context_index[feature_context or target_context]
    train_indices = [context_index[name] for name in train_contexts]
    source = tensor[train_indices]
    shared = source.mean(axis=0)
    residual = (source - shared[None, :, :]).reshape(len(train_indices), -1)
    _, singular_values, vt = np.linalg.svd(residual, full_matrices=False)
    maximum_rank = max(1, min(len(train_indices) - 1, vt.shape[0]))
    effective_rank = max(1, min(rank, maximum_rank))
    loading = vt[:effective_rank]
    source_scores = residual @ loading.T
    design, penalty = _control_design(dataset, contexts, train_indices)
    target_scores = _ridge_map(
        design,
        penalty,
        train_indices,
        feature_index,
        source_scores,
        alpha,
    )
    predicted_residual = (target_scores @ loading).reshape(shared.shape)
    prediction = shared + predicted_residual
    total_energy = float(np.sum(singular_values**2))
    retained_energy = float(np.sum(singular_values[:effective_rank] ** 2))
    return prediction, {
        "context_rank": int(effective_rank),
        "context_alpha": float(alpha),
        "residual_energy_retained": retained_energy / max(total_energy, 1e-12),
        "source_residual_center_error": float(
            np.mean(np.abs(residual.mean(axis=0)))
        ),
    }


def _select_candidate(
    candidates: list[dict[str, object]], selection_rule: str
) -> dict[str, object]:
    ranked = sorted(
        candidates,
        key=lambda row: (
            -float(row["systema_pearson_delta"]),
            float(row["rmse"]),
            int(row["rank"]),
            -float(row["alpha"]),
            float(row["rho"]),
            -float(row["floor"]),
        ),
    )
    if selection_rule == "max_mean":
        return ranked[0]
    if selection_rule != "one_se":
        raise ValueError(f"unknown selection rule: {selection_rule}")
    threshold = float(ranked[0]["systema_pearson_delta"]) - float(
        ranked[0]["score_se"]
    )
    eligible = [
        row
        for row in candidates
        if float(row["systema_pearson_delta"]) >= threshold
    ]
    return sorted(
        eligible,
        key=lambda row: (
            float(row["rho"]),
            int(row["rank"]),
            -float(row["alpha"]),
            -float(row["floor"]),
            -float(row["systema_pearson_delta"]),
        ),
    )[0]


def select_context_mode_gate(
    dataset,
    outer_target: str,
    ranks: list[int],
    alphas: list[float],
    rhos: list[float],
    floors: list[float],
    selection_rule: str,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    contexts, _, tensor = balanced_tensor(dataset)
    context_index = {name: index for index, name in enumerate(contexts)}
    source_contexts = [name for name in contexts if name != outer_target]
    maximum_supported_rank = max(1, len(source_contexts) - 2)
    ranks = [rank for rank in ranks if rank <= maximum_supported_rank]
    if not ranks:
        raise ValueError(
            f"no rank is supported by inner folds; maximum is {maximum_supported_rank}"
        )
    fold_cache = []
    for inner_target in source_contexts:
        inner_train = [name for name in source_contexts if name != inner_target]
        source = tensor[[context_index[name] for name in inner_train]]
        truth = tensor[context_index[inner_target]]
        fold_cache.append((inner_target, inner_train, source, truth))

    candidates = []
    for rank in ranks:
        for alpha in alphas:
            raw_predictions = []
            for inner_target, inner_train, source, truth in fold_cache:
                raw, _ = context_mode_prediction(
                    dataset, inner_target, inner_train, rank, alpha
                )
                raw_predictions.append((source, raw, truth))
            for rho in rhos:
                for floor in floors:
                    scores = []
                    errors = []
                    center_errors = []
                    for source, raw, truth in raw_predictions:
                        prediction, diagnostic = gated_prediction(
                            source, raw, rho, floor
                        )
                        reference = truth.mean(axis=0, keepdims=True)
                        scores.append(
                            float(
                                np.mean(
                                    _row_correlations(
                                        truth - reference,
                                        prediction - reference,
                                    )
                                )
                            )
                        )
                        errors.append(
                            float(np.sqrt(np.mean((truth - prediction) ** 2)))
                        )
                        center_errors.append(
                            diagnostic["source_gate_center_error"]
                        )
                    candidates.append(
                        {
                            "outer_target_context": outer_target,
                            "rank": rank,
                            "alpha": alpha,
                            "rho": rho,
                            "floor": floor,
                            "systema_pearson_delta": float(np.mean(scores)),
                            "score_std": float(np.std(scores, ddof=1)),
                            "score_se": float(
                                np.std(scores, ddof=1) / np.sqrt(len(scores))
                            ),
                            "rmse": float(np.mean(errors)),
                            "source_gate_center_error": float(
                                np.mean(center_errors)
                            ),
                        }
                    )
    return _select_candidate(candidates, selection_rule), candidates


def nested_context_mode_loco(
    dataset,
    ranks: list[int],
    alphas: list[float],
    rhos: list[float],
    floors: list[float],
    selection_rule: str = "one_se",
    effect_threshold: float = 0.25,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    contexts, _, tensor = balanced_tensor(dataset)
    context_index = {name: index for index, name in enumerate(contexts)}
    results = []
    tuning = []
    for outer_target in contexts:
        source_contexts = [name for name in contexts if name != outer_target]
        selected, rows = select_context_mode_gate(
            dataset,
            outer_target,
            ranks,
            alphas,
            rhos,
            floors,
            selection_rule,
        )
        tuning.extend(rows)
        raw, factor_diagnostic = context_mode_prediction(
            dataset,
            outer_target,
            source_contexts,
            int(selected["rank"]),
            float(selected["alpha"]),
        )
        source = tensor[[context_index[name] for name in source_contexts]]
        gated, gate_diagnostic = gated_prediction(
            source,
            raw,
            float(selected["rho"]),
            float(selected["floor"]),
        )
        base = predict_balanced(
            dataset,
            outer_target,
            source_contexts,
            alpha_additive=float(selected["alpha"]),
            alpha_interaction=float(selected["alpha"]),
        )
        truth = tensor[context_index[outer_target]]
        for method, prediction in {
            "source_copy_mean": base["source_copy_mean"],
            "context_mode_low_rank_raw": raw,
            "context_mode_centered_gate": gated,
        }.items():
            row = {
                "split": f"level2_loco_{outer_target}",
                "target_context": outer_target,
                "method": method,
                "selected_rank": selected["rank"] if method != "source_copy_mean" else "",
                "selected_alpha": selected["alpha"] if method != "source_copy_mean" else "",
                "selected_rho": selected["rho"] if method.endswith("gate") else "",
                "selected_floor": selected["floor"] if method.endswith("gate") else "",
                "selection_rule": selection_rule if method.endswith("gate") else "",
                "source_gate_center_error": (
                    gate_diagnostic["source_gate_center_error"]
                    if method.endswith("gate")
                    else ""
                ),
                "residual_energy_retained": (
                    factor_diagnostic["residual_energy_retained"]
                    if method != "source_copy_mean"
                    else ""
                ),
                **evaluate(
                    truth,
                    prediction,
                    np.repeat(outer_target, len(truth)),
                    effect_threshold,
                ),
            }
            results.append(row)
    return results, tuning


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--ranks", default="1,2")
    parser.add_argument("--alphas", default="0.01,0.1,1,10,100")
    parser.add_argument("--rhos", default="0.5,1,2")
    parser.add_argument("--floors", default="0.05,0.1")
    parser.add_argument("--selection-rule", choices=("max_mean", "one_se"), default="one_se")
    parser.add_argument("--effect-threshold", type=float, default=0.25)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tuning-output", required=True)
    args = parser.parse_args()
    results, tuning = nested_context_mode_loco(
        load_dataset(args.input),
        [int(value) for value in args.ranks.split(",") if value],
        [float(value) for value in args.alphas.split(",") if value],
        [float(value) for value in args.rhos.split(",") if value],
        [float(value) for value in args.floors.split(",") if value],
        args.selection_rule,
        args.effect_threshold,
    )
    write_csv(results, args.output)
    write_csv(tuning, args.tuning_output)
    print(f"saved {args.output} {args.tuning_output}")


if __name__ == "__main__":
    main()
