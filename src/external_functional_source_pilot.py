"""Exploratory source-environment test of a DepMap functional-state gate.

This is not an independent Level-2 confirmation: both Perturb-seq panels have
already informed method development. The DepMap model excludes related target
cell-line families before fitting, and target perturbation responses enter only
the final scoring step for each held-out context/donor.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from balanced_loco import balanced_tensor
from benchmark import load_dataset
from depmap_expression_gate import design, predict, rank_percentiles
from functional_context_gate import functional_gate


FAMILIES = {
    "main": ("K562", "RPE1", "HEPG2", "JURKAT"),
    "feng": ("EIPL", "FIAJ", "IUDW", "JEJF", "KOLF", "OIKD", "PAAB", "PIPW", "TOLG", "ZAPK"),
}


def normalize(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def metadata_exclusions(path: Path, model_ids: np.ndarray, panel: str) -> tuple[np.ndarray, list[dict[str, str]], dict]:
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8-sig")))
    if len({row["ModelID"] for row in rows}) != len(rows):
        raise ValueError("duplicated ModelID in Model.csv")
    by_id = {row["ModelID"]: row for row in rows}
    missing = set(model_ids) - set(by_id)
    if missing:
        raise ValueError(f"metadata lacks {len(missing)} paired ModelIDs")
    families = FAMILIES[panel]
    excluded = []
    keep = []
    for model_id in model_ids:
        row = by_id[str(model_id)]
        fields = (row.get("CellLineName", ""), row.get("StrippedCellLineName", ""), row.get("CCLEName", ""))
        tokens = [normalize(value) for value in fields]
        hits = [family for family in families if any(family in token for token in tokens)]
        keep.append(not hits)
        if hits:
            excluded.append({"model_id": str(model_id), "cell_line": row.get("CellLineName", ""), "matched_families": ",".join(hits)})
    digest = hashlib.sha256(path.read_bytes()).hexdigest().upper()
    return np.asarray(keep, dtype=bool), excluded, {"metadata_rows": len(rows), "metadata_sha256": digest, "all_paired_ids_resolved": True}


def panel_controls(dataset, contexts: list[str], features: np.ndarray) -> np.ndarray:
    if dataset.controls is None or dataset.control_contexts is None:
        raise ValueError("panel lacks context controls")
    genes = {normalize(str(gene)): index for index, gene in enumerate(dataset.genes)}
    indices = [genes[normalize(str(gene))] for gene in features]
    control_index = {str(context): index for index, context in enumerate(dataset.control_contexts)}
    matrix = np.stack([dataset.controls[control_index[context], indices] for context in contexts])
    if not np.all(np.isfinite(matrix)):
        raise ValueError("panel controls contain missing values")
    return matrix


def donor(context: str) -> str:
    return context.split("_")[0].lower()


def score(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    """The two predeclared feasibility metrics, without costly retrieval."""
    reference = truth.mean(axis=0, keepdims=True)
    centered_truth = truth - reference
    centered_prediction = prediction - reference
    centered_truth -= centered_truth.mean(axis=1, keepdims=True)
    centered_prediction -= centered_prediction.mean(axis=1, keepdims=True)
    denominator = np.maximum(np.linalg.norm(centered_truth, axis=1) * np.linalg.norm(centered_prediction, axis=1), 1e-12)
    correlation = np.sum(centered_truth * centered_prediction, axis=1) / denominator
    return {
        "systema_pearson_delta": float(np.mean(correlation)),
        "rmse": float(np.sqrt(np.mean((truth - prediction) ** 2))),
    }


def run(panel_path: Path, paired_path: Path, metadata_path: Path, panel_name: str) -> dict:
    panel = load_dataset(panel_path)
    contexts, perturbations, responses = balanced_tensor(panel)
    contexts = list(map(str, contexts))
    perturbations = list(map(str, perturbations))
    with np.load(paired_path, allow_pickle=False) as data:
        model_ids = np.asarray(data["model_ids"], dtype=str)
        external_x = np.asarray(data["baseline_expression"], dtype=np.float64)
        external_y = np.asarray(data["gene_effect"], dtype=np.float64)
        expression_genes = np.asarray(data["expression_genes"], dtype=str)
        external_targets = np.asarray(data["perturbation_genes"], dtype=str)
    keep, excluded, metadata_report = metadata_exclusions(metadata_path, model_ids, panel_name)
    if panel_name == "main" and not {"K562", "RPE1", "HEPG2", "JURKAT"} <= {hit for row in excluded for hit in row["matched_families"].split(",")}:
        raise ValueError("not all main target cell-line families were found and excluded")
    target_index = {normalize(str(gene)): index for index, gene in enumerate(perturbations)}
    matched = [(index, target_index[normalize(str(gene))]) for index, gene in enumerate(external_targets) if normalize(str(gene)) in target_index]
    external_columns, response_columns = zip(*matched)
    response_columns = np.asarray(response_columns, dtype=int)
    external_y = external_y[:, external_columns]
    response_names = [perturbations[index] for index in response_columns]
    responses = responses[:, response_columns, :]

    controls = panel_controls(panel, contexts, expression_genes)
    external_rank = rank_percentiles(external_x[keep])
    control_rank = rank_percentiles(controls)
    train_x, context_x = design(external_rank, control_rank, seed=20260923)
    functional_state, _ = predict(train_x, context_x, external_y[keep], alpha=1000.0)
    random = np.random.default_rng(20260923)
    shuffled_y = external_y[keep][random.permutation(np.sum(keep))]
    shuffled_state, _ = predict(train_x, context_x, shuffled_y, alpha=1000.0)

    rows = []
    for target_index_context, context in enumerate(contexts):
        if panel_name == "feng":
            source_indices = [index for index, other in enumerate(contexts) if donor(other) != donor(context)]
        else:
            source_indices = [index for index in range(len(contexts)) if index != target_index_context]
        source = responses[source_indices]
        truth = responses[target_index_context]
        core = source.mean(axis=0)
        prediction, gate_info = functional_gate(source, functional_state[source_indices], functional_state[target_index_context])
        shuffled_prediction, _ = functional_gate(source, shuffled_state[source_indices], shuffled_state[target_index_context])
        wrong_predictions = [
            functional_gate(source, functional_state[source_indices], functional_state[wrong])[0]
            for wrong in source_indices
        ]
        core_metrics = score(truth, core)
        gate_metrics = score(truth, prediction)
        shuffled_metrics = score(truth, shuffled_prediction)
        wrong_systema = [score(truth, wrong)["systema_pearson_delta"] for wrong in wrong_predictions]
        rows.append({
            "context": context,
            "heldout_donor": donor(context) if panel_name == "feng" else None,
            "n_source_contexts": len(source_indices),
            "source_copy_systema": core_metrics["systema_pearson_delta"],
            "gate_systema": gate_metrics["systema_pearson_delta"],
            "systema_gain": gate_metrics["systema_pearson_delta"] - core_metrics["systema_pearson_delta"],
            "source_copy_rmse": core_metrics["rmse"],
            "gate_rmse": gate_metrics["rmse"],
            "permuted_prior_systema": shuffled_metrics["systema_pearson_delta"],
            "correct_minus_mean_wrong_systema": gate_metrics["systema_pearson_delta"] - float(np.mean(wrong_systema)),
            "gate": gate_info,
        })
    gains = np.asarray([row["systema_gain"] for row in rows])
    return {
        "status": "exploratory_source_environment_feasibility_not_independent_confirmation",
        "panel": panel_name,
        "panel_path": str(panel_path),
        "paired_path": str(paired_path),
        "metadata_path": str(metadata_path),
        **metadata_report,
        "n_external_models_before_exclusion": len(model_ids),
        "n_external_models_after_exclusion": int(np.sum(keep)),
        "excluded_models": excluded,
        "n_contexts": len(contexts),
        "n_matched_perturbations": len(response_names),
        "n_response_genes": responses.shape[2],
        "external_transform": "within-row average rank; train-only imputation/standardization/PCA50; fixed Ridge alpha=1000",
        "split": "held-out context" if panel_name == "main" else "held-out donor (all its clones)",
        "results": rows,
        "macro_source_copy_systema": float(np.mean([row["source_copy_systema"] for row in rows])),
        "macro_gate_systema": float(np.mean([row["gate_systema"] for row in rows])),
        "macro_systema_gain": float(np.mean(gains)),
        "fraction_positive_contexts": float(np.mean(gains > 0)),
        "macro_correct_minus_mean_wrong_systema": float(np.mean([row["correct_minus_mean_wrong_systema"] for row in rows])),
        "note": "No held-out Perturb-seq response is used for training, but both panels have informed prior research choices. Model.csv has no release-quarter proof; verify common DepMap release provenance before publication. This evaluates only matched perturbations.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--panel-name", choices=("main", "feng"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.panel, args.paired, args.metadata, args.panel_name)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("n_external_models_after_exclusion", "n_matched_perturbations", "macro_source_copy_systema", "macro_gate_systema", "macro_systema_gain", "fraction_positive_contexts", "macro_correct_minus_mean_wrong_systema")}, indent=2))


if __name__ == "__main__":
    main()
