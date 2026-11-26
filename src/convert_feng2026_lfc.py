"""Convert the Feng targeted-screen table into a balanced LOCO effects archive.

Targets are included only by availability across all cell lines. Output genes
are selected solely by unperturbed control expression, never by response.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np


def rows(path: Path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader)
        expected = [
            "Target", "Expressed_Gene_Symbol", "Expressed_Gene_Ens_ID",
            "Cell_Line", "wt_expr", "lfc", "pval_adj",
        ]
        if header != expected:
            raise ValueError(f"unexpected columns: {header}")
        yield from reader


def convert(input_path: Path, audit_path: Path, output_path: Path, n_genes: int) -> dict[str, object]:
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit["duplicate_genes_in_pair"] or audit["repeated_pair_blocks"] or audit["gene_set_mismatch_pairs"]:
        raise ValueError("input must have one identical gene panel per target-line pair")
    if audit["invalid_numeric_rows_by_column"].get("lfc", 0) or audit["invalid_numeric_rows_by_column"].get("wt_expr", 0):
        raise ValueError("input has nonfinite effects or controls")
    contexts = sorted(audit["cell_lines"])
    perturbations = sorted(audit["shared_targets"])
    control_by_line: dict[str, dict[str, float]] = {}
    gene_id: dict[str, str] = {}
    first_target_by_line: dict[str, str] = {}
    for row in rows(input_path):
        target, gene, ensembl, line, wt_expr = row[:5]
        if line not in first_target_by_line:
            first_target_by_line[line] = target
            control_by_line[line] = {}
        if target == first_target_by_line[line]:
            control_by_line[line][gene] = float(wt_expr)
            gene_id[gene] = ensembl
    if sorted(control_by_line) != contexts:
        raise ValueError("cell-line mismatch between audit and data")
    available_genes = set.intersection(*(set(control_by_line[c]) for c in contexts))
    human_genes = [g for g in available_genes if gene_id[g].startswith("ENSG")]
    if len(human_genes) < n_genes:
        raise ValueError(f"only {len(human_genes)} aligned human genes")
    genes = sorted(
        human_genes,
        key=lambda g: (-float(np.mean([control_by_line[c][g] for c in contexts])), g),
    )[:n_genes]
    genes = sorted(genes)
    context_index = {name: index for index, name in enumerate(contexts)}
    perturbation_index = {name: index for index, name in enumerate(perturbations)}
    gene_index = {name: index for index, name in enumerate(genes)}
    tensor = np.full((len(contexts), len(perturbations), len(genes)), np.nan, dtype=np.float32)
    for row in rows(input_path):
        target, gene, _, line, _, lfc, _ = row
        p = perturbation_index.get(target)
        g = gene_index.get(gene)
        if p is not None and g is not None:
            tensor[context_index[line], p, g] = float(lfc)
    if not np.isfinite(tensor).all():
        raise ValueError(f"converted archive contains {np.count_nonzero(~np.isfinite(tensor))} missing/nonfinite values")
    controls = np.asarray(
        [[control_by_line[c][g] for g in genes] for c in contexts], dtype=np.float32
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        effects=tensor.reshape(-1, len(genes)),
        contexts=np.repeat(np.asarray(contexts), len(perturbations)),
        perturbations=np.tile(np.asarray(perturbations), len(contexts)),
        genes=np.asarray(genes),
        controls=controls,
        control_contexts=np.asarray(contexts),
    )
    return {
        "source": str(input_path),
        "output": str(output_path),
        "n_contexts": len(contexts),
        "n_balanced_perturbations": len(perturbations),
        "n_output_genes": len(genes),
        "selection": "targets present in every line; top genes by across-line wild-type expression",
        "effect_definition": "published adjusted log-fold change, not main-panel mean-log1p pseudobulk difference",
        "control_definition": "published wt_expr by line and gene, checked for consistent gene panel",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--n-genes", type=int, default=2000)
    args = parser.parse_args()
    result = convert(args.input, args.audit, args.output, args.n_genes)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"saved {args.output}: {result['n_contexts']} × {result['n_balanced_perturbations']} × {result['n_output_genes']}")


if __name__ == "__main__":
    main()
