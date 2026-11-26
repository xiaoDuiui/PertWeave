"""DepMap PCA50 -> Ridge core under strict target-context-zero-shot LOCO.

This is the response-aligned shared-core comparator inspired by Molina--Zhang,
not an environment-conditioned predictor. The PCA and response map are fitted
only on source-context perturbation genes/responses. Balanced source repeats
are collapsed exactly to their mean for the Ridge objective.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np

from balanced_loco import balanced_tensor
from benchmark import evaluate, load_dataset, write_csv


def _normalize(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def _metadata_keep(path: Path, model_ids: np.ndarray) -> tuple[np.ndarray, int]:
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8-sig")))
    by_id = {row["ModelID"]: row for row in rows}
    if set(model_ids) - set(by_id):
        raise ValueError("metadata does not resolve every DepMap model ID")
    families = ("K562", "RPE1", "HEPG2", "JURKAT")
    keep = []
    found = set()
    for model_id in model_ids:
        row = by_id[str(model_id)]
        tokens = [
            _normalize(row.get(field, ""))
            for field in ("CellLineName", "StrippedCellLineName", "CCLEName")
        ]
        hits = {family for family in families if any(family in token for token in tokens)}
        found |= hits
        keep.append(not hits)
    if set(families) - found:
        raise ValueError("not all target cell-line families were found in metadata")
    return np.asarray(keep, dtype=bool), int(np.sum(~np.asarray(keep, dtype=bool)))


def pca_coordinates(train: np.ndarray, test: np.ndarray, rank: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0, keepdims=True)
    centered = train - mean
    dimension = min(rank, min(centered.shape) - 1)
    if dimension < 1:
        raise ValueError("not enough perturbation profiles for PCA")
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((centered.shape[1], min(dimension + 12, min(centered.shape))))
    sketch = centered @ omega
    for _ in range(2):
        sketch = centered @ (centered.T @ sketch)
    q, _ = np.linalg.qr(sketch, mode="reduced")
    _, _, vt = np.linalg.svd(q.T @ centered, full_matrices=False)
    components = vt[:dimension].T
    return centered @ components, (test - mean) @ components


def fit_ridge_core(
    source_responses: np.ndarray,
    train_profiles: np.ndarray,
    test_profiles: np.ndarray,
    alpha: float = 10.0,
    rank: int = 50,
    seed: int = 20260923,
) -> np.ndarray:
    if source_responses.ndim != 3 or source_responses.shape[1] != train_profiles.shape[0]:
        raise ValueError("source responses must be contexts x perturbations x genes")
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    x_train, x_test = pca_coordinates(train_profiles, test_profiles, rank, seed)
    # For a balanced design, fitting the repeated descriptors paired with every
    # source-context response is equivalent to fitting their mean with alpha/C.
    y_mean = source_responses.mean(axis=0)
    intercept = y_mean.mean(axis=0)
    coefficients = np.linalg.solve(
        x_train.T @ x_train + (alpha / source_responses.shape[0]) * np.eye(x_train.shape[1]),
        x_train.T @ (y_mean - intercept),
    )
    return intercept + x_test @ coefficients


def run(panel: Path, descriptors: Path, output: Path, predictions: Path, rank: int, alpha: float, seed: int, prior_name: str = "depmap", metadata: Path | None = None) -> None:
    dataset = load_dataset(panel)
    contexts, targets, tensor = balanced_tensor(dataset)
    with np.load(descriptors, allow_pickle=False) as data:
        if {"perturbations", "profiles"} <= set(data.files):
            profile_names = [str(name).upper() for name in data["perturbations"]]
            profiles = np.asarray(data["profiles"], dtype=np.float64)
            model_ids = np.asarray(data["depmap_model_ids"], dtype=str) if "depmap_model_ids" in data.files else None
        elif {"gene_names", "embeddings"} <= set(data.files):
            profile_names = [str(name).upper() for name in data["gene_names"]]
            profiles = np.asarray(data["embeddings"], dtype=np.float64)
            model_ids = None
        else:
            raise ValueError("descriptor NPZ must contain perturbations/profiles or gene_names/embeddings")
    if profiles.shape[0] != len(profile_names) or len(set(profile_names)) != len(profile_names):
        raise ValueError("invalid or duplicated perturbation profiles")
    if not np.all(np.isfinite(profiles)):
        raise ValueError("perturbation profiles contain non-finite values")
    if metadata is not None:
        if model_ids is None or profiles.shape[1] != len(model_ids):
            raise ValueError("metadata exclusion requires a matching depmap_model_ids axis")
        keep, excluded_count = _metadata_keep(metadata, model_ids)
        profiles = profiles[:, keep]
    lookup = dict(zip(profile_names, profiles))
    included = [index for index, target in enumerate(targets) if target.upper() in lookup]
    if len(included) < rank + 2:
        raise ValueError(f"only {len(included)} common perturbations have {prior_name} profiles")
    names = [targets[index] for index in included]
    matched_profiles = np.stack([lookup[name.upper()] for name in names])
    tensor = tensor[:, included]
    rows = []
    predictions_by_context = []
    for target_index, target in enumerate(contexts):
        source = np.delete(tensor, target_index, axis=0)
        truth = tensor[target_index]
        copy = source.mean(axis=0)
        aligned = fit_ridge_core(source, matched_profiles, matched_profiles, alpha, rank, seed)
        core_label = f"{prior_name}_pca_ridge_core"
        for label, prediction in (("source_copy_matched", copy), (core_label, aligned)):
            rows.append({
                "target_context": target,
                "method": label,
                "n_perturbations": len(names),
                "pca_rank": rank if label == core_label else "",
                "ridge_alpha_repeated_source_objective": alpha if label == core_label else "",
                "prior_name": prior_name,
                **evaluate(truth, prediction, np.repeat(target, len(names)), 0.25),
            })
        predictions_by_context.append(aligned)
    output.parent.mkdir(parents=True, exist_ok=True)
    predictions.parent.mkdir(parents=True, exist_ok=True)
    write_csv(rows, output)
    np.savez_compressed(
        predictions,
        contexts=np.asarray(contexts),
        perturbations=np.asarray(names),
        genes=np.asarray(dataset.genes),
        predicted_effects=np.asarray(predictions_by_context, dtype=np.float32),
        predictions=np.asarray(predictions_by_context, dtype=np.float32),
    )
    for row in rows:
        print(row["target_context"], row["method"], "Systema", round(row["systema_pearson_delta"], 5))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--descriptors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=50)
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--prior-name", default="depmap")
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args()
    run(args.panel, args.descriptors, args.output, args.predictions, args.rank, args.alpha, args.seed, args.prior_name, args.metadata)


if __name__ == "__main__":
    main()
