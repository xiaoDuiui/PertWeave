"""Cross-fitted calibration of anchored and departure response branches.

The source-anchored transport model predicts a target response as an anchor
plus a transported departure.  This experiment asks whether the two branches
have systematic, gene-specific amplitude bias that can be estimated without
reading the held-out target.  Each source context is treated as a pseudo target
in turn.  The resulting out-of-context predictions and truths fit a shrinkage
calibrator for the anchor and departure branches separately.  Perturbation-
blocked cross-validation selects all calibration hyperparameters, and a zero
blend exactly recovers the frozen transport prediction.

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
from latent_gate import randomized_basis


EPS = 1e-12


def load_common(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    names = payload.get("common_perturbations")
    if not isinstance(names, list) or not names:
        raise ValueError("common perturbation manifest has no ordered list")
    return [str(value) for value in names]


def load_transport_selection(path: Path) -> dict[str, dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = [
        row for row in payload["selections"]
        if row.get("variant") == "fixed_lambda_1"
    ]
    output = {str(row["target_context"]): row for row in rows}
    if len(output) != 4:
        raise ValueError("expected four fixed_lambda_1 selections")
    return output


def anchored_transport_components(
    tensor: np.ndarray,
    design: np.ndarray,
    source_indices: list[int],
    target_index: int,
    rank: int,
    rho: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the deterministic anchor and transported low-rank departure."""
    source = np.asarray(tensor[source_indices], dtype=np.float64)
    anchor = source.mean(axis=0)
    departure = source - anchor[None, :, :]
    basis = randomized_basis(departure.reshape(-1, departure.shape[-1]), rank, seed)
    latent = departure @ basis.T
    x_source = design[source_indices, 1:]
    x_target = design[target_index, 1:]
    slope = np.linalg.lstsq(
        x_source,
        latent.reshape(len(source_indices), -1),
        rcond=None,
    )[0].reshape(x_source.shape[1], departure.shape[1], basis.shape[0])
    transported = rho * np.einsum("d,dpr->pr", x_target, slope) @ basis
    return anchor, transported


def fit_branch_calibrator(
    anchor: np.ndarray,
    departure: np.ndarray,
    truth: np.ndarray,
    ridge: float,
    affine: bool,
) -> dict[str, np.ndarray | bool | float]:
    """Fit independent gene-wise regressions, shrunk towards [anchor+departure]."""
    if not (anchor.shape == departure.shape == truth.shape):
        raise ValueError("calibration tensors must share shape")
    n_samples, n_genes = truth.shape
    prior = np.asarray([0.0, 1.0, 1.0] if affine else [1.0, 1.0])
    n_features = len(prior)
    gram = np.empty((n_genes, n_features, n_features), dtype=np.float64)
    rhs = np.empty((n_genes, n_features), dtype=np.float64)
    aa = np.sum(anchor * anchor, axis=0)
    ad = np.sum(anchor * departure, axis=0)
    dd = np.sum(departure * departure, axis=0)
    ay = np.sum(anchor * truth, axis=0)
    dy = np.sum(departure * truth, axis=0)
    if affine:
        sum_a = np.sum(anchor, axis=0)
        sum_d = np.sum(departure, axis=0)
        gram[:, 0, 0] = n_samples
        gram[:, 0, 1] = gram[:, 1, 0] = sum_a
        gram[:, 0, 2] = gram[:, 2, 0] = sum_d
        gram[:, 1, 1] = aa
        gram[:, 1, 2] = gram[:, 2, 1] = ad
        gram[:, 2, 2] = dd
        rhs[:, 0] = np.sum(truth, axis=0)
        rhs[:, 1] = ay
        rhs[:, 2] = dy
    else:
        gram[:, 0, 0] = aa
        gram[:, 0, 1] = gram[:, 1, 0] = ad
        gram[:, 1, 1] = dd
        rhs[:, 0] = ay
        rhs[:, 1] = dy
    penalty = ridge * np.eye(n_features, dtype=np.float64)
    gram += penalty[None, :, :]
    rhs += (penalty @ prior)[None, :]
    coefficients = np.linalg.solve(gram, rhs).T
    return {
        "coefficients": coefficients,
        "affine": affine,
        "ridge": float(ridge),
    }


def apply_branch_calibrator(
    model: dict[str, np.ndarray | bool | float],
    anchor: np.ndarray,
    departure: np.ndarray,
) -> np.ndarray:
    coefficients = np.asarray(model["coefficients"], dtype=np.float64)
    if bool(model["affine"]):
        return coefficients[0][None, :] + coefficients[1][None, :] * anchor + coefficients[2][None, :] * departure
    return coefficients[0][None, :] * anchor + coefficients[1][None, :] * departure


def perturbation_folds(n_perturbations: int, n_folds: int, seed: int) -> list[np.ndarray]:
    order = np.random.default_rng(seed).permutation(n_perturbations)
    return [part for part in np.array_split(order, n_folds) if len(part)]


def select_calibrator(
    anchors: np.ndarray,
    departures: np.ndarray,
    truths: np.ndarray,
    contexts: np.ndarray,
    perturbation_ids: np.ndarray,
    ridges: list[float],
    blends: list[float],
    affine_options: list[bool],
    n_folds: int,
    seed: int,
    worst_context_tolerance: float,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    del n_folds, seed
    # The generalization unit is a cellular context, not a perturbation row.
    # Leaving one pseudo-target context out prevents a gene-wise calibrator
    # from exploiting systematic bias that is specific to the same contexts
    # on which its hyperparameters are evaluated.
    folds = np.unique(contexts)
    baseline_systema = {}
    for fold in folds:
        valid = contexts == fold
        metric = evaluate(
            truths[valid],
            anchors[valid] + departures[valid],
            contexts[valid],
            0.25,
        )
        baseline_systema[str(fold)] = float(metric["systema_pearson_delta"])
    rows: list[dict[str, object]] = []
    for affine in affine_options:
        for ridge in ridges:
            for blend in blends:
                scores, errors, pears, aps = [], [], [], []
                for fold in folds:
                    valid = contexts == fold
                    train = ~valid
                    base = anchors[valid] + departures[valid]
                    if blend == 0:
                        prediction = base
                    else:
                        model = fit_branch_calibrator(
                            anchors[train], departures[train], truths[train], ridge, affine
                        )
                        calibrated = apply_branch_calibrator(
                            model, anchors[valid], departures[valid]
                        )
                        prediction = base + blend * (calibrated - base)
                    metric = evaluate(truths[valid], prediction, contexts[valid], 0.25)
                    scores.append(metric["systema_pearson_delta"])
                    errors.append(metric["rmse"])
                    pears.append(metric["pearson_delta"])
                    aps.append(metric["deg_auprc"])
                rows.append(
                    {
                        "affine": affine,
                        "ridge": ridge,
                        "blend": blend,
                        "systema": float(np.mean(scores)),
                        "rmse": float(np.mean(errors)),
                        "pearson": float(np.mean(pears)),
                        "deg_auprc": float(np.mean(aps)),
                        "systema_gain_by_pseudo_context": {
                            str(fold): float(score - baseline_systema[str(fold)])
                            for fold, score in zip(folds, scores)
                        },
                        "worst_context_systema_gain": float(
                            min(
                                score - baseline_systema[str(fold)]
                                for fold, score in zip(folds, scores)
                            )
                        ),
                    }
                )
    eligible = [
        row for row in rows
        if float(row["worst_context_systema_gain"]) >= -worst_context_tolerance
    ]
    if not eligible:
        raise RuntimeError("zero-blend fallback unexpectedly failed robustness filter")
    selected = sorted(
        eligible,
        key=lambda row: (
            -float(row["systema"]),
            -float(row["worst_context_systema_gain"]),
            float(row["rmse"]),
            float(row["blend"]),
            float(row["ridge"]),
            bool(row["affine"]),
        ),
    )[0]
    final = fit_branch_calibrator(
        anchors,
        departures,
        truths,
        float(selected["ridge"]),
        bool(selected["affine"]),
    )
    return {**selected, "model": final}, rows


def run(args: argparse.Namespace) -> None:
    if args.output.exists() or args.predictions.exists():
        raise FileExistsError("candidate outputs are immutable; choose new paths")
    dataset = load_dataset(args.panel)
    contexts, perturbations, tensor = balanced_tensor(dataset)
    context_index = {name: index for index, name in enumerate(contexts)}
    perturbation_index = {name.upper(): index for index, name in enumerate(perturbations)}
    common = load_common(args.common_perturbations)
    evaluation_ids = np.asarray([perturbation_index[name.upper()] for name in common])
    selections = load_transport_selection(args.selection)

    current_cube = np.empty_like(tensor, dtype=np.float32)
    calibrated_cube = np.empty_like(tensor, dtype=np.float32)
    decision_rows: list[dict[str, object]] = []

    for outer_number, target in enumerate(contexts):
        target_index = context_index[target]
        source_indices = [index for index in range(len(contexts)) if index != target_index]
        selected_transport = selections[target]
        rank = int(selected_transport["gene_rank"])
        rho = float(selected_transport["rho"])

        calibration_anchor, calibration_departure, calibration_truth = [], [], []
        calibration_contexts, calibration_ids = [], []
        for inner_number, inner_target in enumerate(source_indices):
            inner_sources = [index for index in source_indices if index != inner_target]
            inner_design, _ = _control_design(dataset, contexts, inner_sources)
            anchor, departure = anchored_transport_components(
                tensor,
                inner_design,
                inner_sources,
                inner_target,
                rank,
                rho,
                args.seed + 1000 * outer_number + 100 * inner_number + rank,
            )
            calibration_anchor.append(anchor)
            calibration_departure.append(departure)
            calibration_truth.append(tensor[inner_target])
            calibration_contexts.extend([contexts[inner_target]] * len(perturbations))
            calibration_ids.append(np.arange(len(perturbations), dtype=int))

        anchors = np.concatenate(calibration_anchor)
        departures = np.concatenate(calibration_departure)
        truths = np.concatenate(calibration_truth)
        labels = np.asarray(calibration_contexts)
        ids = np.concatenate(calibration_ids)
        chosen, candidates = select_calibrator(
            anchors,
            departures,
            truths,
            labels,
            ids,
            args.ridges,
            args.blends,
            args.affine_options,
            args.cv_folds,
            args.seed + 7919 * outer_number,
            args.worst_context_tolerance,
        )

        outer_design, _ = _control_design(dataset, contexts, source_indices)
        outer_anchor, outer_departure = anchored_transport_components(
            tensor,
            outer_design,
            source_indices,
            target_index,
            rank,
            rho,
            args.seed + 10000 + outer_number,
        )
        current = outer_anchor + outer_departure
        calibrated = apply_branch_calibrator(chosen["model"], outer_anchor, outer_departure)
        final = current + float(chosen["blend"]) * (calibrated - current)
        current_cube[target_index] = current.astype(np.float32)
        calibrated_cube[target_index] = final.astype(np.float32)

        serializable = {
            key: value for key, value in chosen.items() if key != "model"
        }
        decision_rows.append(
            {
                "target_context": target,
                "transport_rank": rank,
                "transport_rho": rho,
                "selected": serializable,
                "candidates": candidates,
            }
        )
        print(f"target={target} selected={serializable}", flush=True)

    metric_names = ("systema_pearson_delta", "pearson_delta", "rmse", "deg_auprc")
    by_context: list[dict[str, object]] = []
    for method, cube in (("current_transport", current_cube), ("branch_calibrated", calibrated_cube)):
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
        for method in ("current_transport", "branch_calibrated")
    }
    report = {
        "status": "strict_source_only_cross_fitted_branch_calibration_complete",
        "seed": args.seed,
        "macro": macro,
        "by_context": by_context,
        "decisions": decision_rows,
        "protocol": {
            "contexts": contexts,
            "n_fit_perturbations": len(perturbations),
            "n_evaluation_perturbations": len(evaluation_ids),
            "n_genes": int(tensor.shape[-1]),
            "calibration_tasks": "each outer-source context held out in turn",
            "calibrator_cv_unit": "leave-one-pseudo-target-context-out",
            "target_responses_used_for_fitting_or_selection": False,
            "zero_blend_exactly_recovers_current_transport": True,
            "worst_pseudo_context_systema_tolerance": args.worst_context_tolerance,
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
        branch_calibrated=calibrated_cube[:, evaluation_ids],
    )
    print(json.dumps(macro, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--common-perturbations", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--ridges", default="0.1,1,10,100,1000")
    parser.add_argument("--blends", default="0,0.25,0.5,0.75,1")
    parser.add_argument("--affine-options", default="false,true")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--worst-context-tolerance", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20260924)
    args = parser.parse_args()
    args.ridges = [float(value) for value in args.ridges.split(",") if value]
    args.blends = [float(value) for value in args.blends.split(",") if value]
    args.affine_options = [value.strip().lower() == "true" for value in args.affine_options.split(",")]
    return args


if __name__ == "__main__":
    run(parse_args())
