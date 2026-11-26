"""Condition-level cross-context perturbation benchmark for Phase 1.

The canonical input is an ``.npz`` archive with one row per
context--perturbation condition:

``effects``          float array [n_conditions, n_genes]
``contexts``         string array [n_conditions]
``perturbations``    string array [n_conditions]
``genes``            string array [n_genes]

Optional arrays expose target-context controls and perturbation embeddings:

``controls``                 float array [n_contexts, n_genes]
``control_contexts``         string array [n_contexts]
``perturbation_embeddings``  float array [n_perturbations, d]
``embedding_perturbations``  string array [n_perturbations]

Only NumPy and the Python standard library are required. This keeps the first
benchmark runnable before the full scPert environment is restored.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Iterable

import numpy as np


EPS = 1e-12


@dataclass(frozen=True)
class EffectDataset:
    effects: np.ndarray
    contexts: np.ndarray
    perturbations: np.ndarray
    genes: np.ndarray
    controls: np.ndarray | None = None
    control_contexts: np.ndarray | None = None
    perturbation_embeddings: np.ndarray | None = None
    embedding_perturbations: np.ndarray | None = None


@dataclass(frozen=True)
class Split:
    name: str
    level: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    target_context: str | None = None
    heldout_perturbations: tuple[str, ...] = ()


def _strings(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=str)


def load_dataset(path: str | Path) -> EffectDataset:
    with np.load(path, allow_pickle=False) as data:
        missing = {"effects", "contexts", "perturbations", "genes"} - set(data.files)
        if missing:
            raise ValueError(f"{path}: missing required arrays {sorted(missing)}")
        kwargs = {
            "effects": np.asarray(data["effects"], dtype=np.float64),
            "contexts": _strings(data["contexts"]),
            "perturbations": _strings(data["perturbations"]),
            "genes": _strings(data["genes"]),
        }
        optional = (
            "controls",
            "control_contexts",
            "perturbation_embeddings",
            "embedding_perturbations",
        )
        for key in optional:
            if key in data.files:
                value = np.asarray(data[key])
                kwargs[key] = _strings(value) if key.endswith("contexts") or key.startswith("embedding_") else value.astype(np.float64)
    dataset = EffectDataset(**kwargs)
    validate_dataset(dataset)
    return dataset


def save_dataset(dataset: EffectDataset, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "effects": np.asarray(dataset.effects, dtype=np.float32),
        "contexts": _strings(dataset.contexts),
        "perturbations": _strings(dataset.perturbations),
        "genes": _strings(dataset.genes),
    }
    for key in (
        "controls",
        "control_contexts",
        "perturbation_embeddings",
        "embedding_perturbations",
    ):
        value = getattr(dataset, key)
        if value is not None:
            payload[key] = np.asarray(value)
    np.savez_compressed(output, **payload)


def validate_dataset(dataset: EffectDataset) -> None:
    if dataset.effects.ndim != 2:
        raise ValueError("effects must be a 2D condition-by-gene array")
    n_conditions, n_genes = dataset.effects.shape
    if len(dataset.contexts) != n_conditions or len(dataset.perturbations) != n_conditions:
        raise ValueError("contexts and perturbations must match the number of effect rows")
    if len(dataset.genes) != n_genes:
        raise ValueError("genes must match the number of effect columns")
    if not np.all(np.isfinite(dataset.effects)):
        raise ValueError("effects contain NaN or infinite values")
    if len(np.unique(dataset.genes)) != len(dataset.genes):
        raise ValueError("genes must be unique")
    if dataset.controls is not None or dataset.control_contexts is not None:
        if dataset.controls is None or dataset.control_contexts is None:
            raise ValueError("controls and control_contexts must be supplied together")
        if dataset.controls.shape != (len(dataset.control_contexts), n_genes):
            raise ValueError("controls must have shape [n_control_contexts, n_genes]")
        if len(np.unique(dataset.control_contexts)) != len(dataset.control_contexts):
            raise ValueError("control_contexts must be unique")
        missing_controls = set(np.unique(dataset.contexts)) - set(dataset.control_contexts)
        if missing_controls:
            raise ValueError(f"missing target controls for contexts {sorted(missing_controls)}")
    if dataset.perturbation_embeddings is not None or dataset.embedding_perturbations is not None:
        if dataset.perturbation_embeddings is None or dataset.embedding_perturbations is None:
            raise ValueError("perturbation_embeddings and embedding_perturbations must be supplied together")
        if dataset.perturbation_embeddings.ndim != 2:
            raise ValueError("perturbation_embeddings must be 2D")
        if len(dataset.embedding_perturbations) != dataset.perturbation_embeddings.shape[0]:
            raise ValueError("embedding perturbation names do not match embedding rows")


def _condition_means(dataset: EffectDataset) -> dict[tuple[str, str], np.ndarray]:
    buckets: dict[tuple[str, str], list[np.ndarray]] = {}
    for context, perturbation, effect in zip(
        dataset.contexts, dataset.perturbations, dataset.effects
    ):
        buckets.setdefault((str(context), str(perturbation)), []).append(effect)
    return {key: np.mean(values, axis=0) for key, values in buckets.items()}


def balanced_decomposition(dataset: EffectDataset) -> dict[str, object]:
    """ANOVA-style decomposition on perturbations observed in every context."""
    contexts = sorted(np.unique(dataset.contexts).tolist())
    by_context = {
        context: set(dataset.perturbations[dataset.contexts == context].tolist())
        for context in contexts
    }
    shared = sorted(set.intersection(*(by_context[c] for c in contexts))) if contexts else []
    if not shared:
        return {"shared_perturbations": 0, "variance_fractions": {}}
    means = _condition_means(dataset)
    tensor = np.stack(
        [np.stack([means[(context, perturbation)] for perturbation in shared]) for context in contexts]
    )
    grand = tensor.mean(axis=(0, 1), keepdims=True)
    context_component = tensor.mean(axis=1, keepdims=True) - grand
    perturbation_component = tensor.mean(axis=0, keepdims=True) - grand
    interaction = tensor - grand - context_component - perturbation_component
    components = {
        "global": np.broadcast_to(grand, tensor.shape),
        "context": np.broadcast_to(context_component, tensor.shape),
        "perturbation": np.broadcast_to(perturbation_component, tensor.shape),
        "context_x_perturbation": interaction,
    }
    energies = {name: float(np.sum(value * value)) for name, value in components.items()}
    total = max(sum(energies.values()), EPS)
    return {
        "shared_perturbations": len(shared),
        "contexts": contexts,
        "variance_fractions": {name: energy / total for name, energy in energies.items()},
    }


def dataset_audit(dataset: EffectDataset) -> dict[str, object]:
    contexts = sorted(np.unique(dataset.contexts).tolist())
    perturbation_sets = {
        context: set(dataset.perturbations[dataset.contexts == context].tolist())
        for context in contexts
    }
    pairwise = {
        f"{left}::{right}": len(perturbation_sets[left] & perturbation_sets[right])
        for left, right in combinations(contexts, 2)
    }
    thresholds = (0.1, 0.25, 0.5)
    sparsity = {
        str(threshold): float(np.mean(np.abs(dataset.effects) >= threshold))
        for threshold in thresholds
    }
    control_similarity: dict[str, float] = {}
    if dataset.controls is not None and dataset.control_contexts is not None:
        lookup = {str(c): dataset.controls[i] for i, c in enumerate(dataset.control_contexts)}
        for left, right in combinations(contexts, 2):
            a, b = lookup[left], lookup[right]
            if np.std(a) <= EPS or np.std(b) <= EPS:
                similarity = 0.0
            else:
                similarity = float(np.corrcoef(a, b)[0, 1])
            control_similarity[f"{left}::{right}"] = similarity
    return {
        "n_conditions": int(dataset.effects.shape[0]),
        "n_genes": int(dataset.effects.shape[1]),
        "contexts": contexts,
        "conditions_per_context": {
            context: int(np.sum(dataset.contexts == context)) for context in contexts
        },
        "perturbations_per_context": {
            context: len(perturbation_sets[context]) for context in contexts
        },
        "pairwise_perturbation_overlap": pairwise,
        "effect_density_by_abs_threshold": sparsity,
        "control_pearson": control_similarity,
        "balanced_decomposition": balanced_decomposition(dataset),
    }


def make_splits(
    dataset: EffectDataset,
    level: int,
    seed: int = 0,
    holdout_fraction: float = 0.2,
) -> list[Split]:
    contexts = sorted(np.unique(dataset.contexts).tolist())
    perturbations = sorted(np.unique(dataset.perturbations).tolist())
    rng = np.random.default_rng(seed)
    if level == 1:
        count = max(1, int(round(len(perturbations) * holdout_fraction)))
        heldout = tuple(sorted(rng.choice(perturbations, count, replace=False).tolist()))
        test = np.flatnonzero(np.isin(dataset.perturbations, heldout))
        train = np.flatnonzero(~np.isin(dataset.perturbations, heldout))
        return [Split("level1_unseen_perturbation", 1, train, test, heldout_perturbations=heldout)]
    if level == 2:
        output = []
        for target in contexts:
            train = np.flatnonzero(dataset.contexts != target)
            source_perturbations = set(dataset.perturbations[train].tolist())
            test = np.flatnonzero(
                (dataset.contexts == target)
                & np.isin(dataset.perturbations, sorted(source_perturbations))
            )
            output.append(Split(f"level2_loco_{target}", 2, train, test, target_context=target))
        return output
    if level == 3:
        output = []
        for target in contexts:
            available = sorted(np.unique(dataset.perturbations[dataset.contexts == target]).tolist())
            count = max(1, int(round(len(available) * holdout_fraction)))
            heldout = tuple(sorted(rng.choice(available, count, replace=False).tolist()))
            train = np.flatnonzero(
                (dataset.contexts != target) & ~np.isin(dataset.perturbations, heldout)
            )
            test = np.flatnonzero(
                (dataset.contexts == target) & np.isin(dataset.perturbations, heldout)
            )
            output.append(
                Split(
                    f"level3_joint_{target}",
                    3,
                    train,
                    test,
                    target_context=target,
                    heldout_perturbations=heldout,
                )
            )
        return output
    raise ValueError("level must be 1, 2, or 3")


def assert_no_leakage(dataset: EffectDataset, split: Split) -> None:
    if len(split.train_idx) == 0 or len(split.test_idx) == 0:
        raise ValueError(f"{split.name}: empty train or test set")
    if set(split.train_idx.tolist()) & set(split.test_idx.tolist()):
        raise ValueError(f"{split.name}: row leakage")
    if split.level in (2, 3):
        target_contexts = set(dataset.contexts[split.test_idx].tolist())
        if target_contexts & set(dataset.contexts[split.train_idx].tolist()):
            raise ValueError(f"{split.name}: target response context appears in training")
    if split.level in (1, 3):
        heldout = set(dataset.perturbations[split.test_idx].tolist())
        if heldout & set(dataset.perturbations[split.train_idx].tolist()):
            raise ValueError(f"{split.name}: held-out perturbation appears in training")


def _ridge_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, alpha: float) -> np.ndarray:
    x_mean = x_train.mean(axis=0, keepdims=True)
    x_scale = x_train.std(axis=0, keepdims=True)
    x_scale[x_scale < 1e-8] = 1.0
    x_train = (x_train - x_mean) / x_scale
    x_test = (x_test - x_mean) / x_scale
    y_mean = y_train.mean(axis=0, keepdims=True)
    y_centered = y_train - y_mean
    n, p = x_train.shape
    if p <= n:
        system = x_train.T @ x_train + alpha * np.eye(p)
        coefficients = np.linalg.solve(system, x_train.T @ y_centered)
        prediction = x_test @ coefficients
    else:
        system = x_train @ x_train.T + alpha * np.eye(n)
        dual = np.linalg.solve(system, y_centered)
        prediction = x_test @ x_train.T @ dual
    return y_mean + prediction


def _perturbation_features(dataset: EffectDataset) -> tuple[dict[str, np.ndarray], int]:
    perturbations = sorted(np.unique(dataset.perturbations).tolist())
    if dataset.perturbation_embeddings is not None and dataset.embedding_perturbations is not None:
        lookup = {
            str(name): np.asarray(dataset.perturbation_embeddings[index], dtype=np.float64)
            for index, name in enumerate(dataset.embedding_perturbations)
        }
        dimension = dataset.perturbation_embeddings.shape[1]
        return {name: lookup.get(name, np.zeros(dimension)) for name in perturbations}, dimension
    eye = np.eye(len(perturbations), dtype=np.float64)
    return {name: eye[index] for index, name in enumerate(perturbations)}, len(perturbations)


def _context_features(
    dataset: EffectDataset, train_idx: np.ndarray, rank: int = 3
) -> dict[str, np.ndarray]:
    contexts = sorted(np.unique(dataset.contexts).tolist())
    if dataset.controls is None or dataset.control_contexts is None:
        return {context: np.zeros(1, dtype=np.float64) for context in contexts}
    lookup = {str(name): dataset.controls[index] for index, name in enumerate(dataset.control_contexts)}
    train_contexts = sorted(np.unique(dataset.contexts[train_idx]).tolist())
    train = np.stack([lookup[name] for name in train_contexts]).astype(np.float64)
    mean = train.mean(axis=0, keepdims=True)
    centered = train - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    actual_rank = max(1, min(rank, len(train_contexts) - 1, vt.shape[0]))
    basis = vt[:actual_rank]
    normalizer = math.sqrt(max(train.shape[1], 1))
    return {name: ((lookup[name][None, :] - mean) @ basis.T / normalizer).ravel() for name in contexts}


def _design(
    dataset: EffectDataset,
    train_idx: np.ndarray,
    rows: np.ndarray,
    interaction: bool,
) -> np.ndarray:
    perturbation_features, _ = _perturbation_features(dataset)
    context_features = _context_features(dataset, train_idx)
    output = []
    for index in rows:
        p = perturbation_features[str(dataset.perturbations[index])]
        c = context_features[str(dataset.contexts[index])]
        parts = [p, c]
        if interaction:
            parts.append(np.outer(p, c).ravel())
        output.append(np.concatenate(parts))
    return np.stack(output)


def _source_copy(dataset: EffectDataset, split: Split, nearest: bool) -> np.ndarray:
    y_train = dataset.effects[split.train_idx]
    global_mean = y_train.mean(axis=0)
    source: dict[str, dict[str, list[np.ndarray]]] = {}
    for idx in split.train_idx:
        perturbation = str(dataset.perturbations[idx])
        context = str(dataset.contexts[idx])
        source.setdefault(perturbation, {}).setdefault(context, []).append(dataset.effects[idx])
    source_means = {
        p: {c: np.mean(values, axis=0) for c, values in contexts.items()}
        for p, contexts in source.items()
    }
    control_lookup = None
    if nearest and dataset.controls is not None and dataset.control_contexts is not None:
        control_lookup = {str(c): dataset.controls[i] for i, c in enumerate(dataset.control_contexts)}
    predictions = []
    for idx in split.test_idx:
        perturbation = str(dataset.perturbations[idx])
        target = str(dataset.contexts[idx])
        candidates = source_means.get(perturbation, {})
        if not candidates:
            predictions.append(global_mean)
        elif not nearest or control_lookup is None:
            predictions.append(np.mean(list(candidates.values()), axis=0))
        else:
            target_control = control_lookup[target]
            similarities = {}
            for context in candidates:
                source_control = control_lookup[context]
                similarities[context] = (
                    float(np.corrcoef(target_control, source_control)[0, 1])
                    if np.std(target_control) > EPS and np.std(source_control) > EPS
                    else -1.0
                )
            best = max(similarities, key=similarities.get)
            predictions.append(candidates[best])
    return np.stack(predictions)


def predict_baselines(
    dataset: EffectDataset,
    split: Split,
    alpha: float = 10.0,
    low_rank: int = 10,
) -> dict[str, np.ndarray]:
    assert_no_leakage(dataset, split)
    train, test = split.train_idx, split.test_idx
    y_train = dataset.effects[train]
    additive_train = _design(dataset, train, train, interaction=False)
    additive_test = _design(dataset, train, test, interaction=False)
    interaction_train = _design(dataset, train, train, interaction=True)
    interaction_test = _design(dataset, train, test, interaction=True)
    predictions = {
        "zero": np.zeros((len(test), dataset.effects.shape[1])),
        "train_mean": np.repeat(y_train.mean(axis=0, keepdims=True), len(test), axis=0),
        "source_copy_mean": _source_copy(dataset, split, nearest=False),
        "source_copy_nearest": _source_copy(dataset, split, nearest=True),
        "ridge_additive": _ridge_predict(additive_train, y_train, additive_test, alpha),
        "ridge_interaction": _ridge_predict(interaction_train, y_train, interaction_test, alpha),
    }
    centered = y_train - y_train.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    rank = max(1, min(low_rank, vt.shape[0], len(y_train) - 1))
    basis = vt[:rank]
    latent = centered @ basis.T
    latent_prediction = _ridge_predict(interaction_train, latent, interaction_test, alpha)
    predictions[f"lowrank_ridge_r{rank}"] = y_train.mean(axis=0, keepdims=True) + latent_prediction @ basis
    return predictions


def _row_correlations(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.sum(a * b, axis=1) / np.maximum(denominator, EPS)


def _average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    positives = int(labels.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    ranked = labels[order]
    precision = np.cumsum(ranked) / np.arange(1, len(ranked) + 1)
    return float(np.sum(precision * ranked) / positives)


def _retrieval_pds(y_true: np.ndarray, y_pred: np.ndarray, contexts: np.ndarray) -> float:
    scores = []
    for context in np.unique(contexts):
        mask = contexts == context
        true = y_true[mask]
        pred = y_pred[mask]
        if len(true) < 2:
            continue
        similarity = pred @ true.T
        similarity /= np.maximum(
            np.linalg.norm(pred, axis=1)[:, None] * np.linalg.norm(true, axis=1)[None, :],
            EPS,
        )
        diagonal = np.diag(similarity)
        denominator = max(len(true) - 1, 1)
        for row, match in zip(similarity, diagonal):
            better = np.count_nonzero(row > match)
            equal = np.count_nonzero(row == match)
            rank = better + (equal - 1) / 2.0
            scores.append(1.0 - rank / denominator)
    return float(np.mean(scores)) if scores else float("nan")


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    contexts: np.ndarray,
    effect_threshold: float = 0.25,
) -> dict[str, float]:
    residual = y_true - y_pred
    labels = np.abs(y_true) >= effect_threshold
    aps = [_average_precision(label, np.abs(score)) for label, score in zip(labels, y_pred)]
    valid_aps = [value for value in aps if np.isfinite(value)]
    direction_denominator = max(int(labels.sum()), 1)
    direction_accuracy = float(np.sum((np.sign(y_true) == np.sign(y_pred)) & labels) / direction_denominator)
    systema_true = np.zeros_like(y_true)
    systema_pred = np.zeros_like(y_pred)
    for context in np.unique(contexts):
        mask = contexts == context
        reference = y_true[mask].mean(axis=0, keepdims=True)
        systema_true[mask] = y_true[mask] - reference
        systema_pred[mask] = y_pred[mask] - reference
    return {
        "rmse": float(np.sqrt(np.mean(residual * residual))),
        "mae": float(np.mean(np.abs(residual))),
        "pearson_delta": float(np.mean(_row_correlations(y_true, y_pred))),
        "systema_pearson_delta": float(np.mean(_row_correlations(systema_true, systema_pred))),
        "deg_auprc": float(np.mean(valid_aps)) if valid_aps else float("nan"),
        "direction_accuracy": direction_accuracy,
        "retrieval_pds": _retrieval_pds(y_true, y_pred, contexts),
    }


def benchmark(
    dataset: EffectDataset,
    splits: Iterable[Split],
    alpha: float = 10.0,
    low_rank: int = 10,
    effect_threshold: float = 0.25,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for split in splits:
        predictions = predict_baselines(dataset, split, alpha=alpha, low_rank=low_rank)
        truth = dataset.effects[split.test_idx]
        contexts = dataset.contexts[split.test_idx]
        for method, prediction in predictions.items():
            rows.append(
                {
                    "split": split.name,
                    "level": split.level,
                    "target_context": split.target_context or "",
                    "n_train": len(split.train_idx),
                    "n_test": len(split.test_idx),
                    "method": method,
                    **evaluate(truth, prediction, contexts, effect_threshold),
                }
            )
    return rows


def write_csv(rows: list[dict[str, object]], path: str | Path) -> None:
    if not rows:
        raise ValueError("no rows to write")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def split_records(splits: Iterable[Split], dataset: EffectDataset) -> list[dict[str, object]]:
    records = []
    for split in splits:
        assert_no_leakage(dataset, split)
        records.append(
            {
                "name": split.name,
                "level": split.level,
                "target_context": split.target_context,
                "heldout_perturbations": list(split.heldout_perturbations),
                "n_train": len(split.train_idx),
                "n_test": len(split.test_idx),
                "train_contexts": sorted(np.unique(dataset.contexts[split.train_idx]).tolist()),
                "test_contexts": sorted(np.unique(dataset.contexts[split.test_idx]).tolist()),
            }
        )
    return records


def from_moments(
    specifications: list[str],
    control: str,
    pseudocount: float,
    clip: float,
    min_cells: int,
    input_scale: str = "counts_cpm_log2fc",
) -> EffectDataset:
    loaded = []
    gene_sets = []
    for specification in specifications:
        if "=" not in specification:
            raise ValueError("moments must be supplied as CONTEXT=PATH")
        context, raw_path = specification.split("=", 1)
        with np.load(raw_path, allow_pickle=False) as data:
            current_genes = _strings(data["genes"])
            groups = _strings(data["groups"])
            sums = np.asarray(data["sums"], dtype=np.float64)
            counts = np.asarray(data["counts"], dtype=np.int64)
        loaded.append((context, raw_path, current_genes, groups, sums, counts))
        gene_sets.append(set(current_genes.tolist()))
    common_genes = sorted(set.intersection(*gene_sets)) if gene_sets else []
    if not common_genes:
        raise ValueError("moment files have no common genes")
    genes = np.asarray(common_genes)

    effects = []
    contexts = []
    perturbations = []
    controls = []
    control_contexts = []
    for context, raw_path, current_genes, groups, sums, counts in loaded:
        gene_lookup = {name: index for index, name in enumerate(current_genes)}
        gene_indices = np.asarray([gene_lookup[name] for name in genes], dtype=int)
        sums = sums[:, gene_indices]
        control_rows = np.flatnonzero(groups == control)
        if len(control_rows) != 1:
            raise ValueError(f"{raw_path}: expected exactly one {control!r} group")
        means = sums / np.maximum(counts[:, None], 1)
        if input_scale == "counts_cpm_log2fc":
            totals = means.sum(axis=1, keepdims=True)
            transformed = means / np.maximum(totals, EPS) * 1e6
            control_profile = transformed[control_rows[0]]
            control_for_model = np.log1p(control_profile)
        elif input_scale == "log1p_mean_delta":
            transformed = means
            control_profile = transformed[control_rows[0]]
            control_for_model = control_profile
        else:
            raise ValueError(f"unknown input_scale {input_scale!r}")
        controls.append(control_for_model)
        control_contexts.append(context)
        for index, group in enumerate(groups):
            if group == control or counts[index] < min_cells:
                continue
            if input_scale == "counts_cpm_log2fc":
                effect = np.log2(
                    (transformed[index] + pseudocount)
                    / (control_profile + pseudocount)
                )
            else:
                effect = transformed[index] - control_profile
            effects.append(np.clip(effect, -clip, clip))
            contexts.append(context)
            perturbations.append(group)
    if not effects:
        raise ValueError("no eligible perturbation conditions found")
    return EffectDataset(
        effects=np.stack(effects),
        contexts=np.asarray(contexts),
        perturbations=np.asarray(perturbations),
        genes=genes,
        controls=np.stack(controls),
        control_contexts=np.asarray(control_contexts),
    )


def restrict_dataset(
    dataset: EffectDataset,
    top_control_genes: int = 0,
    strict_shared: bool = False,
) -> EffectDataset:
    """Apply response-independent gene and condition restrictions.

    Gene ranking uses control expression only, which is permitted as an input in
    the Level 2 task. ``strict_shared`` retains perturbations observed in every
    context, producing a balanced context-by-perturbation tensor.
    """
    row_mask = np.ones(len(dataset.effects), dtype=bool)
    if strict_shared:
        contexts = np.unique(dataset.contexts)
        sets = [
            set(dataset.perturbations[dataset.contexts == context].tolist())
            for context in contexts
        ]
        shared = sorted(set.intersection(*sets)) if sets else []
        row_mask = np.isin(dataset.perturbations, shared)
    gene_indices = np.arange(len(dataset.genes))
    if top_control_genes > 0:
        if dataset.controls is None:
            raise ValueError("top_control_genes requires control profiles")
        size = min(top_control_genes, len(dataset.genes))
        score = dataset.controls.mean(axis=0)
        gene_indices = np.sort(np.argpartition(score, -size)[-size:])
    restricted = EffectDataset(
        effects=dataset.effects[row_mask][:, gene_indices],
        contexts=dataset.contexts[row_mask],
        perturbations=dataset.perturbations[row_mask],
        genes=dataset.genes[gene_indices],
        controls=None if dataset.controls is None else dataset.controls[:, gene_indices],
        control_contexts=dataset.control_contexts,
        perturbation_embeddings=dataset.perturbation_embeddings,
        embedding_perturbations=dataset.embedding_perturbations,
    )
    validate_dataset(restricted)
    return restricted


def synthetic_dataset(seed: int = 7) -> EffectDataset:
    rng = np.random.default_rng(seed)
    context_names = np.asarray(["K562", "RPE1", "Jurkat", "HepG2"])
    perturbation_names = np.asarray([f"PERT_{index:03d}" for index in range(24)])
    genes = np.asarray([f"GENE_{index:03d}" for index in range(80)])
    context_latent = rng.normal(size=(len(context_names), 3))
    perturbation_latent = rng.normal(size=(len(perturbation_names), 6))
    core_decoder = rng.normal(scale=0.18, size=(6, len(genes)))
    gate_perturbation = rng.normal(size=(len(perturbation_names), 3))
    gate_decoder = rng.normal(scale=0.5, size=(3, len(genes)))
    core = perturbation_latent @ core_decoder
    raw_gate = np.empty((len(context_names), len(perturbation_names), len(genes)))
    for c in range(len(context_names)):
        for p in range(len(perturbation_names)):
            raw_gate[c, p] = (context_latent[c] * gate_perturbation[p]) @ gate_decoder
    centered_gate = np.tanh(raw_gate) - np.tanh(raw_gate).mean(axis=0, keepdims=True)
    response = core[None, :, :] * (1.0 + 0.25 * centered_gate)
    response += rng.normal(scale=0.025, size=response.shape)
    controls = 2.0 + context_latent @ rng.normal(scale=0.3, size=(3, len(genes)))
    contexts = np.repeat(context_names, len(perturbation_names))
    perturbations = np.tile(perturbation_names, len(context_names))
    embeddings = np.concatenate([perturbation_latent, gate_perturbation], axis=1)
    return EffectDataset(
        effects=response.reshape(-1, len(genes)),
        contexts=contexts,
        perturbations=perturbations,
        genes=genes,
        controls=controls,
        control_contexts=context_names,
        perturbation_embeddings=embeddings,
        embedding_perturbations=perturbation_names,
    )


def _json_dump(value: object, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_parser = subparsers.add_parser("audit")
    audit_parser.add_argument("--input", required=True)
    audit_parser.add_argument("--output", required=True)

    split_parser = subparsers.add_parser("splits")
    split_parser.add_argument("--input", required=True)
    split_parser.add_argument("--level", type=int, choices=(1, 2, 3), required=True)
    split_parser.add_argument("--seed", type=int, default=0)
    split_parser.add_argument("--holdout-fraction", type=float, default=0.2)
    split_parser.add_argument("--output", required=True)

    benchmark_parser = subparsers.add_parser("benchmark")
    benchmark_parser.add_argument("--input", required=True)
    benchmark_parser.add_argument("--level", type=int, choices=(1, 2, 3), default=2)
    benchmark_parser.add_argument("--seed", type=int, default=0)
    benchmark_parser.add_argument("--holdout-fraction", type=float, default=0.2)
    benchmark_parser.add_argument("--alpha", type=float, default=10.0)
    benchmark_parser.add_argument("--low-rank", type=int, default=10)
    benchmark_parser.add_argument("--effect-threshold", type=float, default=0.25)
    benchmark_parser.add_argument("--output", required=True)

    moments_parser = subparsers.add_parser("from-moments")
    moments_parser.add_argument("--moments", nargs="+", required=True, metavar="CONTEXT=PATH")
    moments_parser.add_argument("--control", default="non-targeting")
    moments_parser.add_argument("--pseudocount", type=float, default=1.0)
    moments_parser.add_argument("--clip", type=float, default=5.0)
    moments_parser.add_argument("--min-cells", type=int, default=20)
    moments_parser.add_argument(
        "--input-scale",
        choices=("counts_cpm_log2fc", "log1p_mean_delta"),
        default="counts_cpm_log2fc",
    )
    moments_parser.add_argument("--top-control-genes", type=int, default=0)
    moments_parser.add_argument("--strict-shared", action="store_true")
    moments_parser.add_argument("--output", required=True)

    smoke_parser = subparsers.add_parser("smoke")
    smoke_parser.add_argument("--output-dir", required=True)
    smoke_parser.add_argument("--seed", type=int, default=7)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "from-moments":
        dataset = from_moments(
            args.moments,
            args.control,
            args.pseudocount,
            args.clip,
            args.min_cells,
            args.input_scale,
        )
        dataset = restrict_dataset(dataset, args.top_control_genes, args.strict_shared)
        save_dataset(dataset, args.output)
        print(f"saved {args.output}")
        return
    if args.command == "smoke":
        output_dir = Path(args.output_dir)
        dataset = synthetic_dataset(args.seed)
        dataset_path = output_dir / "synthetic_effects.npz"
        save_dataset(dataset, dataset_path)
        _json_dump(dataset_audit(dataset), output_dir / "audit.json")
        splits = make_splits(dataset, level=2, seed=args.seed)
        _json_dump(split_records(splits, dataset), output_dir / "splits_level2.json")
        rows = benchmark(dataset, splits)
        write_csv(rows, output_dir / "baseline_results.csv")
        print(f"smoke benchmark complete: {output_dir}")
        return

    dataset = load_dataset(args.input)
    if args.command == "audit":
        _json_dump(dataset_audit(dataset), args.output)
        print(f"saved {args.output}")
    elif args.command == "splits":
        splits = make_splits(dataset, args.level, args.seed, args.holdout_fraction)
        _json_dump(split_records(splits, dataset), args.output)
        print(f"saved {args.output}")
    elif args.command == "benchmark":
        splits = make_splits(dataset, args.level, args.seed, args.holdout_fraction)
        rows = benchmark(dataset, splits, args.alpha, args.low_rank, args.effect_threshold)
        write_csv(rows, args.output)
        print(f"saved {args.output}")


if __name__ == "__main__":
    main()
