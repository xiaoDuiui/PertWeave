"""Intervention-aware low-rank context modulation under strict Level-2 LOCO.

The transferable core is the mean response across source contexts.  Source
interaction residuals are projected to a source-only gene basis.  Their
context slopes are then smoothed across perturbations using fixed DepMap
functional descriptors.  At inference, target control expression supplies the
context coordinate and the perturbation descriptor supplies its slope.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from balanced_loco import _control_design, balanced_tensor, predict_balanced
from benchmark import evaluate, load_dataset, write_csv
from external_functional_source_pilot import metadata_exclusions
from latent_gate import randomized_basis


EPS = 1e-12


def _alphas(path: Path) -> dict[str, float]:
    result: dict[str, float] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["method"] == "balanced_per_perturbation_ridge" and row.get("selected_alpha"):
                result[row["target_context"]] = float(row["selected_alpha"])
    return result


def descriptor_coordinates(
    profiles: np.ndarray, rank: int, seed: int
) -> np.ndarray:
    """Source-independent PCA coordinates of fixed perturbation descriptors."""
    values = np.asarray(profiles, dtype=np.float64)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("descriptor profiles must be a finite matrix")
    centered = values - values.mean(axis=0, keepdims=True)
    scale = centered.std(axis=0, keepdims=True)
    scale[scale < EPS] = 1.0
    centered /= scale
    maximum = min(centered.shape)
    dimension = max(1, min(rank, maximum - 1))
    rng = np.random.default_rng(seed)
    width = min(maximum, dimension + 12)
    omega = rng.standard_normal((centered.shape[1], width))
    sketch = centered @ omega
    for _ in range(2):
        sketch = centered @ (centered.T @ sketch)
    q, _ = np.linalg.qr(sketch, mode="reduced")
    _, _, vt = np.linalg.svd(q.T @ centered, full_matrices=False)
    coordinates = centered @ vt[:dimension].T
    coordinate_scale = coordinates.std(axis=0, keepdims=True)
    coordinate_scale[coordinate_scale < EPS] = 1.0
    return coordinates / coordinate_scale


def fit_descriptor_smoother(
    descriptors: np.ndarray, targets: np.ndarray, alpha: float
) -> np.ndarray:
    """Ridge-smooth perturbation-specific context slopes."""
    if alpha <= 0:
        raise ValueError("descriptor ridge alpha must be positive")
    x = np.concatenate([np.ones((len(descriptors), 1)), descriptors], axis=1)
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(x.T @ x + alpha * penalty, x.T @ targets)
    return x @ coefficients


def bilinear_prediction(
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
) -> tuple[np.ndarray, dict[str, float]]:
    """Predict a target tensor slice without reading its response values."""
    if not 0 <= rho <= 1:
        raise ValueError("rho must lie in [0,1]")
    source = tensor[source_indices]
    core = source.mean(axis=0)
    residual = source - core[None, :, :]
    basis = randomized_basis(
        residual.reshape(-1, residual.shape[-1]), gene_rank, seed
    )
    latent = residual @ basis.T
    x_source = context_design[source_indices, 1:]
    x_target = context_design[target_index, 1:]
    slope = np.linalg.lstsq(
        x_source, latent.reshape(len(source_indices), -1), rcond=None
    )[0]
    slope = slope.reshape(x_source.shape[1], residual.shape[1], basis.shape[0])
    matched_raw = np.transpose(slope[:, descriptor_indices, :], (1, 0, 2))
    matched_smooth = fit_descriptor_smoother(
        descriptors, matched_raw.reshape(len(descriptors), -1), descriptor_alpha
    ).reshape(len(descriptors), x_source.shape[1], basis.shape[0])
    smoothed = np.zeros((residual.shape[1], x_source.shape[1], basis.shape[0]))
    smoothed[descriptor_indices] = matched_smooth
    correction_latent = np.einsum("d,pdr->pr", x_target, smoothed)
    correction = correction_latent @ basis
    prediction = core + rho * correction
    return prediction, {
        "gene_rank": int(basis.shape[0]),
        "context_rank": int(x_source.shape[1]),
        "descriptor_coverage": float(len(descriptor_indices) / residual.shape[1]),
        "correction_rms": float(np.sqrt(np.mean(correction * correction))),
        "core_rms": float(np.sqrt(np.mean(core * core))),
    }


def _score(truth: np.ndarray, prediction: np.ndarray) -> tuple[float, float]:
    reference = truth.mean(axis=0, keepdims=True)
    left = truth - reference
    right = prediction - reference
    left -= left.mean(axis=1, keepdims=True)
    right -= right.mean(axis=1, keepdims=True)
    denominator = np.maximum(
        np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1), EPS
    )
    correlation = np.sum(left * right, axis=1) / denominator
    return float(np.mean(correlation)), float(np.sqrt(np.mean((truth - prediction) ** 2)))


def run(
    panel_path: Path,
    descriptor_path: Path,
    metadata_path: Path | None,
    baseline_path: Path,
    output_path: Path,
    prediction_path: Path,
    tuning_path: Path,
    gene_ranks: list[int],
    descriptor_ranks: list[int],
    descriptor_alphas: list[float],
    rhos: list[float],
    blends: list[float],
    seed: int,
) -> None:
    dataset = load_dataset(panel_path)
    contexts, perturbations, tensor = balanced_tensor(dataset)
    context_index = {name: index for index, name in enumerate(contexts)}
    perturbation_index = {name.upper(): index for index, name in enumerate(perturbations)}
    selected_alphas = _alphas(baseline_path)
    with np.load(descriptor_path, allow_pickle=False) as data:
        names = np.asarray(data["perturbations"], dtype=str)
        profiles = np.asarray(data["profiles"], dtype=np.float64)
        model_ids = (
            np.asarray(data["depmap_model_ids"], dtype=str)
            if "depmap_model_ids" in data.files
            else None
        )
    n_external_models = profiles.shape[1]
    n_excluded_models = 0
    if metadata_path is not None:
        if model_ids is None:
            raise ValueError("descriptor archive lacks depmap_model_ids")
        if len(model_ids) != profiles.shape[1]:
            raise ValueError("descriptor model axis does not match depmap_model_ids")
        keep, excluded, _ = metadata_exclusions(metadata_path, model_ids, "main")
        profiles = profiles[:, keep]
        n_excluded_models = len(excluded)
        found = {hit for row in excluded for hit in row["matched_families"].split(",")}
        if not {"K562", "RPE1", "HEPG2", "JURKAT"} <= found:
            raise ValueError("not all target cell-line families were excluded")
    matched = [(row, perturbation_index[name.upper()]) for row, name in enumerate(names) if name.upper() in perturbation_index]
    if len(matched) < 100:
        raise ValueError("too few matched perturbation descriptors")
    profile_rows, descriptor_indices = zip(*matched)
    descriptor_indices = np.asarray(descriptor_indices, dtype=int)
    profiles = profiles[np.asarray(profile_rows, dtype=int)]
    descriptor_cache = {
        rank: descriptor_coordinates(profiles, rank, seed + rank)
        for rank in descriptor_ranks
    }

    results: list[dict[str, object]] = []
    tuning: list[dict[str, object]] = []
    predictions: list[np.ndarray] = []
    for outer_number, target in enumerate(contexts):
        target_idx = context_index[target]
        source_names = [name for name in contexts if name != target]
        source_indices = [context_index[name] for name in source_names]
        design, _ = _control_design(dataset, contexts, source_indices)
        candidates: list[dict[str, object]] = []
        for gene_rank in gene_ranks:
            for descriptor_rank in descriptor_ranks:
                for descriptor_alpha in descriptor_alphas:
                    for rho in rhos:
                        fold_cache = []
                        for inner_number, inner_target in enumerate(source_names):
                            inner_idx = context_index[inner_target]
                            inner_source = [idx for idx in source_indices if idx != inner_idx]
                            inner_design, _ = _control_design(dataset, contexts, inner_source)
                            prediction, _ = bilinear_prediction(
                                tensor,
                                inner_design,
                                inner_source,
                                inner_idx,
                                descriptor_indices,
                                descriptor_cache[descriptor_rank],
                                gene_rank,
                                descriptor_alpha,
                                rho,
                                seed + 1000 * outer_number + 100 * inner_number + gene_rank,
                            )
                            ridge = predict_balanced(
                                dataset,
                                inner_target,
                                [contexts[index] for index in inner_source],
                                selected_alphas[target],
                                selected_alphas[target],
                            )["balanced_per_perturbation_ridge"]
                            fold_cache.append((tensor[inner_idx], ridge, prediction))
                        for blend in blends:
                            fold_scores = []
                            fold_errors = []
                            for truth, ridge, prediction in fold_cache:
                                combined = ridge + blend * (prediction - ridge)
                                score, error = _score(truth, combined)
                                fold_scores.append(score)
                                fold_errors.append(error)
                            row = {
                                "outer_target_context": target,
                                "gene_rank": gene_rank,
                                "descriptor_rank": descriptor_rank,
                                "descriptor_alpha": descriptor_alpha,
                                "rho": rho,
                                "blend": blend,
                                "systema_pearson_delta": float(np.mean(fold_scores)),
                                "score_se": float(np.std(fold_scores, ddof=1) / np.sqrt(len(fold_scores))),
                                "rmse": float(np.mean(fold_errors)),
                            }
                            candidates.append(row)
                            tuning.append(row)
        selected = sorted(
            candidates,
            key=lambda row: (
                -float(row["systema_pearson_delta"]),
                float(row["rmse"]),
                int(row["gene_rank"]),
                int(row["descriptor_rank"]),
                float(row["blend"]),
                float(row["rho"]),
            ),
        )[0]
        prediction, diagnostic = bilinear_prediction(
            tensor,
            design,
            source_indices,
            target_idx,
            descriptor_indices,
            descriptor_cache[int(selected["descriptor_rank"])],
            int(selected["gene_rank"]),
            float(selected["descriptor_alpha"]),
            float(selected["rho"]),
            seed + 10000 + outer_number,
        )
        alpha = selected_alphas[target]
        baseline = predict_balanced(dataset, target, source_names, alpha, alpha)
        prediction = baseline["balanced_per_perturbation_ridge"] + float(selected["blend"]) * (
            prediction - baseline["balanced_per_perturbation_ridge"]
        )
        predictions.append(prediction)
        for method, estimate in (
            ("source_copy_mean", baseline["source_copy_mean"]),
            ("balanced_per_perturbation_ridge", baseline["balanced_per_perturbation_ridge"]),
            ("depmap_bilinear_lowrank_modulation", prediction),
        ):
            diagnostic_fields = {
                "gene_rank": "",
                "context_rank": "",
                "descriptor_coverage": "",
                "correction_rms": "",
                "core_rms": "",
            }
            if method.startswith("depmap_"):
                diagnostic_fields.update(diagnostic)
            row = {
                "split": f"level2_loco_{target}",
                "target_context": target,
                "method": method,
                "selected_alpha": alpha if method == "balanced_per_perturbation_ridge" else "",
                "selected_gene_rank": selected["gene_rank"] if method.startswith("depmap_") else "",
                "selected_descriptor_rank": selected["descriptor_rank"] if method.startswith("depmap_") else "",
                "selected_descriptor_alpha": selected["descriptor_alpha"] if method.startswith("depmap_") else "",
                "selected_rho": selected["rho"] if method.startswith("depmap_") else "",
                "selected_blend": selected["blend"] if method.startswith("depmap_") else "",
                "external_models_before_exclusion": n_external_models if method.startswith("depmap_") else "",
                "external_models_excluded": n_excluded_models if method.startswith("depmap_") else "",
                **diagnostic_fields,
                **evaluate(tensor[target_idx], estimate, np.repeat(target, len(perturbations)), 0.25),
            }
            results.append(row)
    write_csv(results, output_path)
    write_csv(tuning, tuning_path)
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        prediction_path,
        contexts=np.asarray(contexts),
        perturbations=np.asarray(perturbations),
        genes=np.asarray(dataset.genes),
        predicted_effects=np.asarray(predictions, dtype=np.float32),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--descriptors", required=True, type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--baselines", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--tuning-output", required=True, type=Path)
    parser.add_argument("--gene-ranks", default="8,16")
    parser.add_argument("--descriptor-ranks", default="16,32")
    parser.add_argument("--descriptor-alphas", default="10,100")
    parser.add_argument("--rhos", default="0.25,0.5,1")
    parser.add_argument("--blends", default="0,0.25,0.5,1")
    parser.add_argument("--seed", type=int, default=20260924)
    args = parser.parse_args()
    run(
        args.panel,
        args.descriptors,
        args.metadata,
        args.baselines,
        args.output,
        args.predictions,
        args.tuning_output,
        [int(value) for value in args.gene_ranks.split(",")],
        [int(value) for value in args.descriptor_ranks.split(",")],
        [float(value) for value in args.descriptor_alphas.split(",")],
        [float(value) for value in args.rhos.split(",")],
        [float(value) for value in args.blends.split(",")],
        args.seed,
    )


if __name__ == "__main__":
    main()
