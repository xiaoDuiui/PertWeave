"""Leakage-safe Jiang 2025 LOCO benchmark with frozen external controls.

The published Jiang weighted-DE tables contain missing log2FC values.  For an
outer target cell line, the model gene panel is therefore selected using only
the five source cell lines.  Missingness in the held-out cell line is used only
to decide which predictions have observable truth at evaluation time.

Context features are log2(TPM + 1) RNA-seq profiles downloaded per cell line
from the public Sanger Cell Model Passports API.  They are independent of the
Jiang perturbation-response labels and are fitted inside each LOCO fold.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from balanced_loco import _select_alpha, balanced_tensor, predict_balanced
from benchmark import EffectDataset, evaluate, write_csv
from constrained_gate import gated_prediction
from context_mode_gate import context_mode_prediction, select_context_mode_gate
from jiang_results_to_effects import _members, parse_result_table
from latent_gate import (
    _row_correlations,
    latent_gated_prediction,
    randomized_basis,
    select_candidate,
)


CONTEXT_FILE_NAMES = {
    "A549": "sanger_A549_rnaseq.csv.zip",
    "BXPC3": "sanger_BXPC3_rnaseq.csv.zip",
    "HAP1": "sanger_HAP1_rnaseq.csv.zip",
    "HT29": "sanger_HT29_rnaseq.csv.zip",
    "K562": "sanger_K562_rnaseq.csv.zip",
    "MCF7": "sanger_MCF7_rnaseq.csv.zip",
}


def _write_heterogeneous_csv(rows: list[dict[str, object]], path: str | Path) -> None:
    """Write diagnostic rows whose baseline and gate fields differ."""
    if not rows:
        raise ValueError("no rows to write")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_response_tensor(
    zip_path: str | Path, pathway: str
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Return contexts, perturbations, genes and response[C, P, G]."""
    pathway = pathway.upper()
    with zipfile.ZipFile(zip_path) as archive:
        members = _members(archive).get(pathway)
        if not members:
            raise ValueError(f"pathway {pathway!r} not found")
        parsed: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        contexts: list[str] | None = None
        common_genes: set[str] | None = None
        for perturbation, member in sorted(members.items()):
            with archive.open(member) as handle:
                current_contexts, genes, values = parse_result_table(handle)
            if contexts is None:
                contexts = current_contexts
            elif current_contexts != contexts:
                raise ValueError(f"context columns differ in {member}")
            parsed[perturbation] = (genes, values)
            gene_set = set(genes.tolist())
            common_genes = (
                gene_set if common_genes is None else common_genes & gene_set
            )

    if contexts is None or not common_genes:
        raise ValueError(f"empty pathway {pathway}")
    perturbations = sorted(parsed)
    genes = np.asarray(sorted(common_genes))
    tensor = np.empty(
        (len(contexts), len(perturbations), len(genes)), dtype=np.float64
    )
    for perturbation_index, perturbation in enumerate(perturbations):
        target_genes, values = parsed[perturbation]
        lookup = {gene: index for index, gene in enumerate(target_genes)}
        ordered = values[[lookup[gene] for gene in genes]]
        tensor[:, perturbation_index, :] = ordered.T
    return contexts, perturbations, genes, tensor


def _read_sanger_profile(path: str | Path) -> tuple[dict[str, float], str]:
    values: dict[str, list[float]] = {}
    sources: set[str] = set()
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"{path}: expected one CSV, found {len(members)}")
        with archive.open(members[0]) as raw:
            handle = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            for row in csv.DictReader(handle):
                raw_value = row.get("rsem_tpm", "")
                if not raw_value:
                    continue
                gene = row["gene_symbol"].upper()
                values.setdefault(gene, []).append(float(raw_value))
                if row.get("data_source"):
                    sources.add(row["data_source"])
    profile = {gene: float(np.mean(current)) for gene, current in values.items()}
    return profile, "+".join(sorted(sources))


def load_sanger_profiles(
    directory: str | Path, contexts: list[str]
) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    directory = Path(directory)
    profiles = {}
    sources = {}
    for context in contexts:
        if context not in CONTEXT_FILE_NAMES:
            raise ValueError(f"no frozen Sanger mapping for {context}")
        path = directory / CONTEXT_FILE_NAMES[context]
        if not path.exists():
            raise FileNotFoundError(path)
        profiles[context], sources[context] = _read_sanger_profile(path)
    return profiles, sources


def load_pseudobulk_profiles(
    path: str | Path, contexts: list[str]
) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    """Load a gene-by-context TSV produced by extract_jiang_controls.R."""
    opener = gzip.open if str(path).endswith(".gz") else open
    profiles = {context: {} for context in contexts}
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or "gene" not in reader.fieldnames:
            raise ValueError(f"{path}: missing gene column")
        missing = set(contexts) - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path}: missing context columns {sorted(missing)}")
        for row in reader:
            gene = row["gene"].upper()
            for context in contexts:
                profiles[context][gene] = float(row[context])
    sources = {context: "Jiang_same_study_IFNG_NT" for context in contexts}
    return profiles, sources


def source_defined_masks(
    tensor: np.ndarray,
    target_index: int,
    external_available: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return training-gene mask and held-out truth-availability mask."""
    source_indices = [index for index in range(tensor.shape[0]) if index != target_index]
    train_mask = np.all(np.isfinite(tensor[source_indices]), axis=(0, 1))
    train_mask &= np.asarray(external_available, dtype=bool)
    target_observed = np.all(np.isfinite(tensor[target_index]), axis=0)
    evaluation_mask = train_mask & target_observed
    return train_mask, evaluation_mask


def _fold_dataset(
    contexts: list[str],
    perturbations: list[str],
    genes: np.ndarray,
    tensor: np.ndarray,
    target_index: int,
    profiles: dict[str, dict[str, float]],
) -> tuple[EffectDataset, np.ndarray, np.ndarray, np.ndarray]:
    external_available = np.asarray(
        [all(gene in profiles[context] for context in contexts) for gene in genes]
    )
    train_mask, evaluation_mask = source_defined_masks(
        tensor, target_index, external_available
    )
    if not np.any(evaluation_mask):
        raise ValueError(f"no evaluable genes for {contexts[target_index]}")
    selected_genes = genes[train_mask]
    fold_tensor = tensor[:, :, train_mask].copy()
    if not np.all(np.isfinite(np.delete(fold_tensor, target_index, axis=0))):
        raise AssertionError("source-defined panel still contains source missingness")
    target_finite = np.isfinite(fold_tensor[target_index])
    fold_tensor[target_index][~target_finite] = 0.0
    controls = np.asarray(
        [
            [profiles[context][gene] for gene in selected_genes]
            for context in contexts
        ],
        dtype=np.float64,
    )
    dataset = EffectDataset(
        effects=fold_tensor.reshape(-1, fold_tensor.shape[-1]),
        contexts=np.repeat(np.asarray(contexts), len(perturbations)),
        perturbations=np.tile(np.asarray(perturbations), len(contexts)),
        genes=selected_genes,
        controls=controls,
        control_contexts=np.asarray(contexts),
    )
    return dataset, fold_tensor, train_mask, evaluation_mask[train_mask]


def _select_gate(
    dataset: EffectDataset,
    contexts: list[str],
    outer_target: str,
    alpha: float,
    ranks: list[int],
    rhos: list[float],
    floors: list[float],
    selection_rule: str,
    seed: int,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    _, _, tensor = balanced_tensor(dataset)
    context_index = {name: index for index, name in enumerate(contexts)}
    source_contexts = [name for name in contexts if name != outer_target]
    maximum_rank = max(ranks)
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
            source.mean(axis=0), maximum_rank, seed + 101 * inner_index
        )
        inner_cache.append((source, raw, truth, basis))

    rows = []
    for rank in ranks:
        for rho in rhos:
            for floor in floors:
                scores = []
                errors = []
                center_errors = []
                for source, raw, truth, basis in inner_cache:
                    prediction, diagnostic = latent_gated_prediction(
                        source, raw, basis[:rank], rho, floor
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
                    errors.append(float(np.sqrt(np.mean((truth - prediction) ** 2))))
                    center_errors.append(diagnostic["source_gate_center_error"])
                rows.append(
                    {
                        "outer_target_context": outer_target,
                        "alpha": alpha,
                        "rank": rank,
                        "rho": rho,
                        "floor": floor,
                        "systema_pearson_delta": float(np.mean(scores)),
                        "score_std": float(np.std(scores, ddof=1)),
                        "score_se": float(np.std(scores, ddof=1) / np.sqrt(len(scores))),
                        "rmse": float(np.mean(errors)),
                        "source_gate_center_error": float(np.mean(center_errors)),
                    }
                )
    return select_candidate(rows, selection_rule), rows


def _cluster_bootstrap(
    paired_rows: list[dict[str, object]],
    method: str,
    reference: str,
    seed: int,
    n_resamples: int,
) -> dict[str, float]:
    by_perturbation: dict[str, list[float]] = {}
    by_key = {
        (str(row["target_context"]), str(row["perturbation"]), str(row["method"])):
        float(row["systema_pearson_delta"])
        for row in paired_rows
    }
    for context, perturbation, current_method in list(by_key):
        if current_method != method:
            continue
        key = (context, perturbation, reference)
        if key not in by_key:
            continue
        by_perturbation.setdefault(perturbation, []).append(
            by_key[(context, perturbation, method)] - by_key[key]
        )
    cluster_values = np.asarray(
        [np.mean(values) for values in by_perturbation.values()], dtype=np.float64
    )
    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples, dtype=np.float64)
    for index in range(n_resamples):
        sample = rng.integers(0, len(cluster_values), len(cluster_values))
        draws[index] = cluster_values[sample].mean()
    return {
        "mean_difference": float(cluster_values.mean()),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "n_perturbation_clusters": int(len(cluster_values)),
    }


def run_benchmark(
    zip_path: str,
    pathway: str,
    sanger_dir: str | None,
    controls_tsv: str | None,
    alphas: list[float],
    ranks: list[int],
    context_ranks: list[int],
    rhos: list[float],
    floors: list[float],
    selection_rule: str,
    effect_threshold: float,
    seed: int,
    bootstrap_resamples: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    contexts, perturbations, genes, raw_tensor = load_response_tensor(
        zip_path, pathway
    )
    if (sanger_dir is None) == (controls_tsv is None):
        raise ValueError("supply exactly one of sanger_dir or controls_tsv")
    if controls_tsv is not None:
        profiles, profile_sources = load_pseudobulk_profiles(controls_tsv, contexts)
        context_feature_source = "Jiang IFNG same-study NT pseudobulk log1p(CPM)"
    else:
        profiles, profile_sources = load_sanger_profiles(str(sanger_dir), contexts)
        context_feature_source = "Sanger Cell Model Passports RNA-seq log2(TPM+1)"
    result_rows = []
    tuning_rows = []
    paired_rows = []
    fold_gene_counts = {}

    for outer_index, outer_target in enumerate(contexts):
        target_index = contexts.index(outer_target)
        dataset, fold_tensor, train_mask, evaluation_mask = _fold_dataset(
            contexts,
            perturbations,
            genes,
            raw_tensor,
            target_index,
            profiles,
        )
        source_contexts = [name for name in contexts if name != outer_target]
        selected_alphas = {}
        for method in ("balanced_additive_ridge", "balanced_per_perturbation_ridge"):
            alpha, score, rows = _select_alpha(
                dataset,
                source_contexts,
                alphas,
                method,
                effect_threshold,
                "systema_pearson_delta",
            )
            selected_alphas[method] = (alpha, score)
            for row in rows:
                tuning_rows.append(
                    {
                        "stage": "baseline",
                        "outer_target_context": outer_target,
                        **row,
                    }
                )

        predictions = predict_balanced(
            dataset,
            outer_target,
            source_contexts,
            alpha_additive=selected_alphas["balanced_additive_ridge"][0],
            alpha_interaction=selected_alphas["balanced_per_perturbation_ridge"][0],
        )
        selected_gate, gate_rows = _select_gate(
            dataset,
            contexts,
            outer_target,
            selected_alphas["balanced_per_perturbation_ridge"][0],
            ranks,
            rhos,
            floors,
            selection_rule,
            seed + 1009 * outer_index,
        )
        tuning_rows.extend({"stage": "gate", **row} for row in gate_rows)

        _, _, balanced = balanced_tensor(dataset)
        context_index = {name: index for index, name in enumerate(contexts)}
        source = balanced[[context_index[name] for name in source_contexts]]
        basis = randomized_basis(
            source.mean(axis=0),
            max(ranks),
            seed + 100_003 + outer_index,
        )
        gated, diagnostic = latent_gated_prediction(
            source,
            predictions["balanced_per_perturbation_ridge"],
            basis[: int(selected_gate["rank"])],
            float(selected_gate["rho"]),
            float(selected_gate["floor"]),
        )
        predictions["constrained_latent_gate"] = gated
        selected_context_gate, context_gate_rows = select_context_mode_gate(
            dataset,
            outer_target,
            context_ranks,
            alphas,
            rhos,
            floors,
            selection_rule,
        )
        tuning_rows.extend(
            {"stage": "context_mode_gate", **row} for row in context_gate_rows
        )
        context_raw, context_factor_diagnostic = context_mode_prediction(
            dataset,
            outer_target,
            source_contexts,
            int(selected_context_gate["rank"]),
            float(selected_context_gate["alpha"]),
        )
        context_gated, context_gate_diagnostic = gated_prediction(
            source,
            context_raw,
            float(selected_context_gate["rho"]),
            float(selected_context_gate["floor"]),
        )
        predictions["context_mode_low_rank_raw"] = context_raw
        predictions["context_mode_centered_gate"] = context_gated

        truth = fold_tensor[target_index][:, evaluation_mask]
        reference = truth.mean(axis=0, keepdims=True)
        fold_gene_counts[outer_target] = {
            "training_genes": int(train_mask.sum()),
            "evaluation_genes": int(evaluation_mask.sum()),
        }
        for method, prediction in predictions.items():
            prediction = prediction[:, evaluation_mask]
            alpha = selected_alphas.get(method, ("", ""))[0]
            row = {
                "split": f"level2_loco_{outer_target}",
                "target_context": outer_target,
                "method": method,
                "n_training_genes": int(train_mask.sum()),
                "n_evaluation_genes": int(evaluation_mask.sum()),
                "selected_alpha": alpha,
                "selected_rank": selected_gate["rank"] if method.endswith("gate") else "",
                "selected_rho": selected_gate["rho"] if method == "constrained_latent_gate" else "",
                "selected_floor": selected_gate["floor"] if method == "constrained_latent_gate" else "",
                "selection_rule": selection_rule if method.endswith("gate") else "",
                "source_gate_center_error": (
                    diagnostic["source_gate_center_error"] if method.endswith("gate") else ""
                ),
                "mean_abs_gate_deviation": (
                    diagnostic["mean_abs_gate_deviation"] if method.endswith("gate") else ""
                ),
                **evaluate(
                    truth,
                    prediction,
                    np.repeat(outer_target, len(perturbations)),
                    effect_threshold,
                ),
            }
            if method.startswith("context_mode_"):
                row.update(
                    {
                        "selected_rank": selected_context_gate["rank"],
                        "selected_alpha": selected_context_gate["alpha"],
                        "selected_rho": (
                            selected_context_gate["rho"] if method.endswith("gate") else ""
                        ),
                        "selected_floor": (
                            selected_context_gate["floor"] if method.endswith("gate") else ""
                        ),
                        "source_gate_center_error": (
                            context_gate_diagnostic["source_gate_center_error"]
                            if method.endswith("gate")
                            else ""
                        ),
                        "mean_abs_gate_deviation": (
                            context_gate_diagnostic["mean_abs_gate_deviation"]
                            if method.endswith("gate")
                            else ""
                        ),
                        "residual_energy_retained": context_factor_diagnostic[
                            "residual_energy_retained"
                        ],
                    }
                )
            result_rows.append(row)
            condition_scores = _row_correlations(
                truth - reference, prediction - reference
            )
            paired_rows.extend(
                {
                    "target_context": outer_target,
                    "perturbation": perturbation,
                    "method": method,
                    "systema_pearson_delta": float(score),
                }
                for perturbation, score in zip(perturbations, condition_scores)
            )

    gate_bootstrap = _cluster_bootstrap(
        paired_rows,
        "constrained_latent_gate",
        "balanced_per_perturbation_ridge",
        seed + 77,
        bootstrap_resamples,
    )
    ridge_bootstrap = _cluster_bootstrap(
        paired_rows,
        "balanced_per_perturbation_ridge",
        "source_copy_mean",
        seed + 88,
        bootstrap_resamples,
    )
    by_method: dict[str, dict[str, float]] = {}
    for method in sorted({str(row["method"]) for row in result_rows}):
        current = [row for row in result_rows if row["method"] == method]
        by_method[method] = {
            metric: float(np.mean([float(row[metric]) for row in current]))
            for metric in (
                "rmse",
                "pearson_delta",
                "systema_pearson_delta",
                "deg_auprc",
                "direction_accuracy",
                "retrieval_pds",
            )
        }
    simple_methods = (
        "source_copy_mean",
        "balanced_additive_ridge",
        "balanced_per_perturbation_ridge",
    )
    strongest_simple = max(
        simple_methods,
        key=lambda method: by_method[method]["systema_pearson_delta"],
    )
    gate_vs_strongest = _cluster_bootstrap(
        paired_rows,
        "constrained_latent_gate",
        strongest_simple,
        seed + 99,
        bootstrap_resamples,
    )
    ridge_rows = {
        str(row["target_context"]): row
        for row in result_rows
        if row["method"] == "balanced_per_perturbation_ridge"
    }
    gate_rows = {
        str(row["target_context"]): row
        for row in result_rows
        if row["method"] == "constrained_latent_gate"
    }
    strongest_rows = {
        str(row["target_context"]): row
        for row in result_rows
        if row["method"] == strongest_simple
    }
    gate_contexts_vs_strongest = int(
        sum(
            float(gate_rows[context]["systema_pearson_delta"])
            > float(strongest_rows[context]["systema_pearson_delta"])
            for context in contexts
        )
    )
    relative_rmse = (
        by_method["constrained_latent_gate"]["rmse"]
        / by_method[strongest_simple]["rmse"]
        - 1.0
    )
    context_gate_bootstrap = _cluster_bootstrap(
        paired_rows,
        "context_mode_centered_gate",
        strongest_simple,
        seed + 111,
        bootstrap_resamples,
    )
    context_gate_rows = {
        str(row["target_context"]): row
        for row in result_rows
        if row["method"] == "context_mode_centered_gate"
    }
    context_gate_contexts_improved = int(
        sum(
            float(context_gate_rows[context]["systema_pearson_delta"])
            > float(strongest_rows[context]["systema_pearson_delta"])
            for context in contexts
        )
    )
    context_gate_relative_rmse = (
        by_method["context_mode_centered_gate"]["rmse"]
        / by_method[strongest_simple]["rmse"]
        - 1.0
    )
    summary = {
        "pathway": pathway.upper(),
        "response_source": "Jiang 2025 published weighted-DE log2FC",
        "context_feature_source": context_feature_source,
        "context_profile_sources": profile_sources,
        "gene_selection": "outer-source-complete; target missingness used only for evaluation availability",
        "n_contexts": len(contexts),
        "n_perturbations": len(perturbations),
        "fold_gene_counts": fold_gene_counts,
        "macro_metrics": by_method,
        "ridge_vs_source_copy_bootstrap": ridge_bootstrap,
        "gate_vs_ridge_bootstrap": gate_bootstrap,
        "strongest_simple_baseline": strongest_simple,
        "gate_vs_strongest_simple_bootstrap": gate_vs_strongest,
        "gate_contexts_improved_vs_strongest": gate_contexts_vs_strongest,
        "gate_relative_rmse_vs_strongest": float(relative_rmse),
        "passes_frozen_pathway_criterion": bool(
            gate_vs_strongest["ci_low"] > 0
            and gate_contexts_vs_strongest >= 4
            and relative_rmse <= 0.05
        ),
        "context_mode_gate_vs_strongest_simple_bootstrap": context_gate_bootstrap,
        "context_mode_gate_contexts_improved_vs_strongest": context_gate_contexts_improved,
        "context_mode_gate_relative_rmse_vs_strongest": float(
            context_gate_relative_rmse
        ),
        "context_mode_gate_passes_frozen_pathway_criterion": bool(
            context_gate_bootstrap["ci_low"] > 0
            and context_gate_contexts_improved >= 4
            and context_gate_relative_rmse <= 0.05
        ),
        "gate_contexts_improved": int(
            sum(
                float(gate_rows[context]["systema_pearson_delta"])
                > float(ridge_rows[context]["systema_pearson_delta"])
                for context in contexts
            )
        ),
        "selection_rule": selection_rule,
    }
    return result_rows, tuning_rows, paired_rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", required=True)
    parser.add_argument("--pathway", required=True)
    parser.add_argument("--sanger-dir")
    parser.add_argument("--controls-tsv")
    parser.add_argument("--alphas", default="0.0001,0.001,0.01,0.1,1,10,100,1000")
    parser.add_argument("--ranks", default="8,16,32")
    parser.add_argument("--context-ranks", default="1,2,3")
    parser.add_argument("--rhos", default="0.5,1,2")
    parser.add_argument("--floors", default="0.05,0.1")
    parser.add_argument("--selection-rule", choices=("max_mean", "one_se"), default="one_se")
    parser.add_argument("--effect-threshold", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=20260921)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tuning-output", required=True)
    parser.add_argument("--paired-output", required=True)
    parser.add_argument("--summary", required=True)
    args = parser.parse_args()
    results, tuning, paired, summary = run_benchmark(
        args.zip,
        args.pathway,
        args.sanger_dir,
        args.controls_tsv,
        [float(value) for value in args.alphas.split(",") if value],
        [int(value) for value in args.ranks.split(",") if value],
        [int(value) for value in args.context_ranks.split(",") if value],
        [float(value) for value in args.rhos.split(",") if value],
        [float(value) for value in args.floors.split(",") if value],
        args.selection_rule,
        args.effect_threshold,
        args.seed,
        args.bootstrap_resamples,
    )
    _write_heterogeneous_csv(results, args.output)
    _write_heterogeneous_csv(tuning, args.tuning_output)
    write_csv(paired, args.paired_output)
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"saved {args.output} {args.summary}")


if __name__ == "__main__":
    main()
