"""Minimal centered, bounded multiplicative gate for strict Level 2 LOCO."""

from __future__ import annotations

import argparse
import csv

import numpy as np

from balanced_loco import balanced_tensor, predict_balanced
from benchmark import evaluate, load_dataset, write_csv


EPS = 1e-12


def gated_prediction(
    source_responses: np.ndarray,
    raw_target_prediction: np.ndarray,
    rho: float,
    floor: float,
) -> tuple[np.ndarray, dict[str, float]]:
    """Apply an identity-decoder version of u * g with bounded gate deviation."""
    if rho <= 0 or floor <= 0:
        raise ValueError("rho and floor must be positive")
    shared = source_responses.mean(axis=0)
    signed_scale = np.where(shared < 0, -1.0, 1.0) * np.maximum(
        np.abs(shared), floor
    )
    source_logits = (source_responses - shared[None, :, :]) / signed_scale[None, :, :]
    source_logit_center = source_logits.mean(axis=0)
    target_logits = (raw_target_prediction - shared) / signed_scale
    source_raw = np.tanh(source_logits - source_logit_center[None, :, :])
    source_raw_center = source_raw.mean(axis=0)
    normalizer = np.maximum(
        1.0,
        np.max(
            np.abs(source_raw - source_raw_center[None, :, :]),
            axis=0,
        ),
    )
    target_deviation = np.clip(
        (
            np.tanh(target_logits - source_logit_center)
            - source_raw_center
        )
        / normalizer,
        -1.0,
        1.0,
    )
    gate = 1.0 + rho * target_deviation
    prediction = shared * gate
    source_gates = 1.0 + rho * (
        source_raw - source_raw_center[None, :, :]
    ) / normalizer[None, :, :]
    return prediction, {
        "rho": float(rho),
        "floor": float(floor),
        "mean_abs_gate_deviation": float(np.mean(np.abs(gate - 1.0))),
        "max_abs_gate_deviation": float(np.max(np.abs(gate - 1.0))),
        "source_gate_center_error": float(
            np.mean(np.abs(source_gates.mean(axis=0) - 1.0))
        ),
        "target_gate_saturation_fraction": float(
            np.mean(np.abs(gate - 1.0) >= 0.95 * rho)
        ),
    }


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


def nested_gate_loco(
    dataset_path: str,
    baseline_path: str,
    rhos: list[float],
    floors: list[float],
    effect_threshold: float = 0.25,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    dataset = load_dataset(dataset_path)
    contexts, _, tensor = balanced_tensor(dataset)
    context_index = {name: index for index, name in enumerate(contexts)}
    selected_alphas = _alphas(baseline_path)
    results = []
    tuning = []
    for outer_target in contexts:
        source_contexts = [name for name in contexts if name != outer_target]
        alpha = selected_alphas[outer_target]
        inner_cache = []
        for inner_target in source_contexts:
            inner_train = [name for name in source_contexts if name != inner_target]
            base = predict_balanced(
                dataset,
                inner_target,
                inner_train,
                alpha_additive=alpha,
                alpha_interaction=alpha,
            )["balanced_per_perturbation_ridge"]
            source = tensor[[context_index[name] for name in inner_train]]
            truth = tensor[context_index[inner_target]]
            inner_cache.append((inner_target, source, base, truth))

        candidates = []
        for rho in rhos:
            for floor in floors:
                scores = []
                errors = []
                center_errors = []
                saturations = []
                for _, source, base, truth in inner_cache:
                    prediction, diagnostic = gated_prediction(source, base, rho, floor)
                    reference = truth.mean(axis=0, keepdims=True)
                    score = np.mean(
                        _row_correlations(truth - reference, prediction - reference)
                    )
                    scores.append(float(score))
                    errors.append(float(np.sqrt(np.mean((truth - prediction) ** 2))))
                    center_errors.append(diagnostic["source_gate_center_error"])
                    saturations.append(diagnostic["target_gate_saturation_fraction"])
                row = {
                    "outer_target_context": outer_target,
                    "alpha": alpha,
                    "rho": rho,
                    "floor": floor,
                    "systema_pearson_delta": float(np.mean(scores)),
                    "rmse": float(np.mean(errors)),
                    "source_gate_center_error": float(np.mean(center_errors)),
                    "target_gate_saturation_fraction": float(np.mean(saturations)),
                }
                candidates.append(row)
                tuning.append(row)
        selected = sorted(
            candidates,
            key=lambda row: (
                -float(row["systema_pearson_delta"]),
                float(row["rmse"]),
                float(row["rho"]),
                float(row["floor"]),
            ),
        )[0]

        base_predictions = predict_balanced(
            dataset,
            outer_target,
            source_contexts,
            alpha_additive=alpha,
            alpha_interaction=alpha,
        )
        source = tensor[[context_index[name] for name in source_contexts]]
        gated, diagnostic = gated_prediction(
            source,
            base_predictions["balanced_per_perturbation_ridge"],
            float(selected["rho"]),
            float(selected["floor"]),
        )
        truth = tensor[context_index[outer_target]]
        for method, prediction in {
            "source_copy_mean": base_predictions["source_copy_mean"],
            "balanced_per_perturbation_ridge": base_predictions[
                "balanced_per_perturbation_ridge"
            ],
            "constrained_multiplicative_gate": gated,
        }.items():
            diagnostic_fields = {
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
                "selected_rho": selected["rho"] if method.endswith("gate") else "",
                "selected_floor": selected["floor"] if method.endswith("gate") else "",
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
    parser.add_argument("--rhos", default="0.1,0.25,0.5,1,2")
    parser.add_argument("--floors", default="0.001,0.01,0.05,0.1")
    parser.add_argument("--effect-threshold", type=float, default=0.25)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tuning-output", required=True)
    args = parser.parse_args()
    results, tuning = nested_gate_loco(
        args.input,
        args.baselines,
        [float(value) for value in args.rhos.split(",") if value],
        [float(value) for value in args.floors.split(",") if value],
        args.effect_threshold,
    )
    write_csv(results, args.output)
    write_csv(tuning, args.tuning_output)
    print(f"saved {args.output} {args.tuning_output}")


if __name__ == "__main__":
    main()
