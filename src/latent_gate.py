"""Low-rank decoder version of the constrained multiplicative response gate."""

from __future__ import annotations

import argparse
import csv

import numpy as np

from balanced_loco import balanced_tensor, predict_balanced
from benchmark import evaluate, load_dataset, write_csv
from constrained_gate import gated_prediction


EPS = 1e-12


def select_candidate(
    candidates: list[dict[str, object]], selection_rule: str
) -> dict[str, object]:
    """Select by the best inner mean or a conservative one-standard-error rule."""
    ranked = sorted(
        candidates,
        key=lambda row: (
            -float(row["systema_pearson_delta"]),
            float(row["rmse"]),
            int(row["rank"]),
            float(row["rho"]),
            float(row["floor"]),
        ),
    )
    if selection_rule == "max_mean":
        return ranked[0]
    if selection_rule != "one_se":
        raise ValueError(f"unknown selection rule: {selection_rule}")
    best = ranked[0]
    threshold = float(best["systema_pearson_delta"]) - float(best["score_se"])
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
            -float(row["floor"]),
            -float(row["systema_pearson_delta"]),
            float(row["rmse"]),
        ),
    )[0]


def randomized_basis(
    matrix: np.ndarray, rank: int, seed: int, oversample: int = 8
) -> np.ndarray:
    """Return an orthonormal response basis using a small randomized SVD."""
    maximum = min(matrix.shape)
    rank = max(1, min(rank, maximum))
    width = min(maximum, rank + oversample)
    rng = np.random.default_rng(seed)
    projection = rng.normal(size=(matrix.shape[1], width))
    sample = matrix @ projection
    sample = matrix @ (matrix.T @ sample)
    q, _ = np.linalg.qr(sample, mode="reduced")
    compressed = q.T @ matrix
    _, _, vt = np.linalg.svd(compressed, full_matrices=False)
    return vt[:rank]


def latent_gated_prediction(
    source_responses: np.ndarray,
    raw_target_prediction: np.ndarray,
    basis: np.ndarray,
    rho: float,
    floor: float,
) -> tuple[np.ndarray, dict[str, float]]:
    shared = source_responses.mean(axis=0)
    source_latent = source_responses @ basis.T
    target_latent = raw_target_prediction @ basis.T
    gated_latent, diagnostics = gated_prediction(
        source_latent, target_latent, rho, floor
    )
    shared_latent = shared @ basis.T
    shared_bypass = shared - shared_latent @ basis
    prediction = shared_bypass + gated_latent @ basis
    diagnostics = {**diagnostics, "rank": int(basis.shape[0])}
    return prediction, diagnostics


def _row_correlations(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = left - left.mean(axis=1, keepdims=True)
    right = right - right.mean(axis=1, keepdims=True)
    return np.sum(left * right, axis=1) / np.maximum(
        np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1), EPS
    )


def _alphas(path: str) -> dict[str, float]:
    output = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (
                row["method"] == "balanced_per_perturbation_ridge"
                and row["selected_alpha"]
            ):
                output[row["target_context"]] = float(row["selected_alpha"])
    return output


def nested_latent_gate_loco(
    dataset_path: str,
    baseline_path: str,
    ranks: list[int],
    rhos: list[float],
    floors: list[float],
    effect_threshold: float = 0.25,
    seed: int = 20260920,
    selection_rule: str = "max_mean",
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    dataset = load_dataset(dataset_path)
    contexts, _, tensor = balanced_tensor(dataset)
    context_index = {name: index for index, name in enumerate(contexts)}
    selected_alphas = _alphas(baseline_path)
    results = []
    tuning = []
    maximum_rank = max(ranks)
    for outer_index, outer_target in enumerate(contexts):
        source_contexts = [name for name in contexts if name != outer_target]
        alpha = selected_alphas[outer_target]
        inner_cache = []
        for inner_index, inner_target in enumerate(source_contexts):
            inner_train = [name for name in source_contexts if name != inner_target]
            raw = predict_balanced(
                dataset,
                inner_target,
                inner_train,
                alpha_additive=alpha,
                alpha_interaction=alpha,
            )["balanced_per_perturbation_ridge"]
            source = tensor[[context_index[name] for name in inner_train]]
            truth = tensor[context_index[inner_target]]
            basis = randomized_basis(
                source.mean(axis=0),
                maximum_rank,
                seed + 101 * outer_index + inner_index,
            )
            inner_cache.append((source, raw, truth, basis))

        candidates = []
        for rank in ranks:
            for rho in rhos:
                for floor in floors:
                    scores = []
                    errors = []
                    center_errors = []
                    for source, raw, truth, full_basis in inner_cache:
                        prediction, diagnostic = latent_gated_prediction(
                            source, raw, full_basis[:rank], rho, floor
                        )
                        reference = truth.mean(axis=0, keepdims=True)
                        scores.append(
                            float(
                                np.mean(
                                    _row_correlations(
                                        truth - reference, prediction - reference
                                    )
                                )
                            )
                        )
                        errors.append(
                            float(np.sqrt(np.mean((truth - prediction) ** 2)))
                        )
                        center_errors.append(diagnostic["source_gate_center_error"])
                    row = {
                        "outer_target_context": outer_target,
                        "alpha": alpha,
                        "rank": rank,
                        "rho": rho,
                        "floor": floor,
                        "systema_pearson_delta": float(np.mean(scores)),
                        "score_std": float(np.std(scores, ddof=1)),
                        "score_se": float(
                            np.std(scores, ddof=1) / np.sqrt(len(scores))
                        ),
                        "rmse": float(np.mean(errors)),
                        "source_gate_center_error": float(np.mean(center_errors)),
                    }
                    candidates.append(row)
                    tuning.append(row)
        selected = select_candidate(candidates, selection_rule)

        base = predict_balanced(
            dataset,
            outer_target,
            source_contexts,
            alpha_additive=alpha,
            alpha_interaction=alpha,
        )
        source = tensor[[context_index[name] for name in source_contexts]]
        basis = randomized_basis(
            source.mean(axis=0), maximum_rank, seed + 1009 + outer_index
        )
        gated, diagnostic = latent_gated_prediction(
            source,
            base["balanced_per_perturbation_ridge"],
            basis[: int(selected["rank"])],
            float(selected["rho"]),
            float(selected["floor"]),
        )
        truth = tensor[context_index[outer_target]]
        for method, prediction in {
            "source_copy_mean": base["source_copy_mean"],
            "balanced_per_perturbation_ridge": base[
                "balanced_per_perturbation_ridge"
            ],
            "constrained_latent_gate": gated,
        }.items():
            diagnostic_fields = {
                "rank": "",
                "rho": "",
                "floor": "",
                "mean_abs_gate_deviation": "",
                "max_abs_gate_deviation": "",
                "source_gate_center_error": "",
                "target_gate_saturation_fraction": "",
            }
            row = {
                "split": f"level2_loco_{outer_target}",
                "target_context": outer_target,
                "method": method,
                "selected_alpha": alpha if method != "source_copy_mean" else "",
                "selected_rank": selected["rank"] if method.endswith("gate") else "",
                "selected_rho": selected["rho"] if method.endswith("gate") else "",
                "selected_floor": selected["floor"] if method.endswith("gate") else "",
                "selection_rule": selection_rule if method.endswith("gate") else "",
                "inner_score_se": selected["score_se"] if method.endswith("gate") else "",
                **diagnostic_fields,
                **evaluate(
                    truth,
                    prediction,
                    np.repeat(outer_target, len(truth)),
                    effect_threshold,
                ),
            }
            if method.endswith("gate"):
                row.update(diagnostic)
            results.append(row)
    return results, tuning


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--baselines", required=True)
    parser.add_argument("--ranks", default="16,32")
    parser.add_argument("--rhos", default="0.5,1,2")
    parser.add_argument("--floors", default="0.05,0.1")
    parser.add_argument("--effect-threshold", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument(
        "--selection-rule", choices=("max_mean", "one_se"), default="max_mean"
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--tuning-output", required=True)
    args = parser.parse_args()
    results, tuning = nested_latent_gate_loco(
        args.input,
        args.baselines,
        [int(value) for value in args.ranks.split(",") if value],
        [float(value) for value in args.rhos.split(",") if value],
        [float(value) for value in args.floors.split(",") if value],
        args.effect_threshold,
        args.seed,
        args.selection_rule,
    )
    write_csv(results, args.output)
    write_csv(tuning, args.tuning_output)
    print(f"saved {args.output} {args.tuning_output}")


if __name__ == "__main__":
    main()
