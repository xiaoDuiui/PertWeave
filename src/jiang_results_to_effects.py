"""Convert Jiang 2025 weighted-DE result tables into balanced effect datasets."""

from __future__ import annotations

import argparse
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np


RESULT_PATTERN = re.compile(
    r"DE_results_all_pathway/Parse_([^/]+)/(.+?)_\1_pathway_DE_results\.txt$"
)


def parse_result_table(handle: object) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return context names, gene IDs and log2FC[gene, context]."""
    if hasattr(handle, "read"):
        payload = handle.read()
    else:
        payload = handle
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8")
    lines = str(payload).splitlines()
    header = lines[0].split()
    log2fc_columns = [
        index for index, name in enumerate(header) if name.startswith("log2FC_")
    ]
    if not log2fc_columns:
        raise ValueError("result table has no log2FC columns")
    contexts = [header[index].removeprefix("log2FC_") for index in log2fc_columns]
    genes = []
    values = []
    for line in lines[1:]:
        fields = line.split()
        if not fields:
            continue
        genes.append(fields[0].upper())
        values.append(
            [
                np.nan if fields[index] == "NA" else float(fields[index])
                for index in log2fc_columns
            ]
        )
    return contexts, np.asarray(genes), np.asarray(values, dtype=np.float64)


def _members(archive: zipfile.ZipFile) -> dict[str, dict[str, str]]:
    output: dict[str, dict[str, str]] = {}
    for name in archive.namelist():
        match = RESULT_PATTERN.fullmatch(name)
        if match:
            pathway, target = match.groups()
            output.setdefault(pathway, {})[target.upper()] = name
    return output


def convert(zip_path: str, output_dir: str) -> dict[str, object]:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {
        "source_zip": zip_path,
        "effect_definition": "published Mixscale weighted-DE log2FC",
        "control_profiles_available": False,
        "pathways": {},
    }
    with zipfile.ZipFile(zip_path) as archive:
        pathway_members = _members(archive)
        for pathway, target_members in sorted(pathway_members.items()):
            parsed = {}
            context_order = None
            common_genes: set[str] | None = None
            total_values = 0
            missing_values = 0
            for target, member in sorted(target_members.items()):
                with archive.open(member) as handle:
                    contexts, genes, values = parse_result_table(handle)
                if context_order is None:
                    context_order = contexts
                elif contexts != context_order:
                    raise ValueError(f"context columns differ in {member}")
                if len(set(genes.tolist())) != len(genes):
                    raise ValueError(f"duplicate genes in {member}")
                parsed[target] = (genes, values)
                genes_set = set(genes.tolist())
                common_genes = (
                    genes_set
                    if common_genes is None
                    else common_genes & genes_set
                )
                total_values += values.size
                missing_values += int(np.isnan(values).sum())

            targets = sorted(parsed)
            genes = np.asarray(sorted(common_genes or set()))
            if context_order is None or not len(genes):
                raise ValueError(f"empty pathway panel: {pathway}")
            tensor = np.empty(
                (len(context_order), len(targets), len(genes)), dtype=np.float32
            )
            for target_index, target in enumerate(targets):
                target_genes, values = parsed[target]
                lookup = {gene: index for index, gene in enumerate(target_genes)}
                ordered = values[[lookup[gene] for gene in genes]]
                tensor[:, target_index, :] = ordered.T

            complete_gene_mask = np.all(np.isfinite(tensor), axis=(0, 1))
            complete_genes = genes[complete_gene_mask]
            tensor = tensor[:, :, complete_gene_mask]
            effects = tensor.reshape(-1, tensor.shape[-1])
            output = output_root / f"jiang2025_{pathway.lower()}_effects.npz"
            np.savez_compressed(
                output,
                effects=effects,
                contexts=np.repeat(np.asarray(context_order), len(targets)),
                perturbations=np.tile(np.asarray(targets), len(context_order)),
                genes=complete_genes,
                source=np.asarray("published_Mixscale_weighted_DE_log2FC"),
            )
            summary["pathways"][pathway] = {
                "output": str(output),
                "n_contexts": len(context_order),
                "contexts": context_order,
                "n_perturbations": len(targets),
                "n_conditions": len(context_order) * len(targets),
                "genes_before_complete_case_filter": len(genes),
                "genes_after_complete_case_filter": len(complete_genes),
                "raw_missing_fraction": missing_values / max(total_values, 1),
                "effect_density_abs_ge_0.1": float(np.mean(np.abs(effects) >= 0.1)),
                "effect_density_abs_ge_0.25": float(np.mean(np.abs(effects) >= 0.25)),
                "effect_density_abs_ge_0.5": float(np.mean(np.abs(effects) >= 0.5)),
            }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--summary", required=True)
    args = parser.parse_args()
    summary = convert(args.zip, args.output_dir)
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"saved {summary_path}")


if __name__ == "__main__":
    main()
