"""Stream-audit Feng 2026 targeted-screen per-line LFC table without loading it.

The audit uses only row availability/format to define a balanced panel. It never
selects targets using effect size, p-values, or response variability.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


REQUIRED = {
    "Target",
    "Expressed_Gene_Symbol",
    "Expressed_Gene_Ens_ID",
    "Cell_Line",
    "wt_expr",
    "lfc",
    "pval_adj",
}


def audit(path: Path) -> dict[str, object]:
    target_by_line: dict[str, set[str]] = defaultdict(set)
    pair_rows: Counter[tuple[str, str]] = Counter()
    rows = 0
    invalid_numeric = Counter()
    duplicate_genes_in_pair = 0
    repeated_pair_blocks = 0
    gene_set_mismatch_pairs = 0
    all_gene_symbols: set[str] = set()
    reference_genes: set[str] | None = None
    seen_pairs: set[tuple[str, str]] = set()
    active_pair: tuple[str, str] | None = None
    active_genes: set[str] = set()

    def finish_pair() -> None:
        nonlocal gene_set_mismatch_pairs, reference_genes
        if active_pair is None:
            return
        if reference_genes is None:
            reference_genes = set(active_genes)
        elif active_genes != reference_genes:
            gene_set_mismatch_pairs += 1

    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        missing = REQUIRED - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        for row in reader:
            pair = (row["Cell_Line"].strip(), row["Target"].strip())
            gene = row["Expressed_Gene_Symbol"].strip()
            if not all((*pair, gene)):
                raise ValueError(f"empty key at data row {rows + 1}")
            if pair != active_pair:
                finish_pair()
                if pair in seen_pairs:
                    repeated_pair_blocks += 1
                seen_pairs.add(pair)
                active_pair = pair
                active_genes = set()
            if gene in active_genes:
                duplicate_genes_in_pair += 1
            active_genes.add(gene)
            all_gene_symbols.add(gene)
            target_by_line[pair[0]].add(pair[1])
            pair_rows[pair] += 1
            rows += 1
            for column in ("wt_expr", "lfc", "pval_adj"):
                try:
                    value = float(row[column])
                    if not math.isfinite(value):
                        invalid_numeric[column] += 1
                except (TypeError, ValueError):
                    invalid_numeric[column] += 1
            if rows % 5_000_000 == 0:
                print(f"scanned {rows:,} rows", flush=True)
    finish_pair()

    lines = sorted(target_by_line)
    shared_targets = sorted(set.intersection(*(target_by_line[line] for line in lines)))
    per_line = {line: len(target_by_line[line]) for line in lines}
    pair_counts = list(pair_rows.values())
    return {
        "input_file": str(path),
        "input_bytes": path.stat().st_size,
        "n_rows": rows,
        "n_cell_lines": len(lines),
        "cell_lines": lines,
        "n_target_line_pairs": len(pair_rows),
        "n_unique_targets": len(set.union(*target_by_line.values())),
        "targets_per_line": per_line,
        "n_targets_shared_across_all_lines": len(shared_targets),
        "shared_targets": shared_targets,
        "n_unique_expressed_gene_symbols": len(all_gene_symbols),
        "reference_pair_gene_count": len(reference_genes or ()),
        "pair_row_count_min": min(pair_counts),
        "pair_row_count_max": max(pair_counts),
        "pair_row_count_distribution": dict(sorted(Counter(pair_counts).items())),
        "gene_set_mismatch_pairs": gene_set_mismatch_pairs,
        "duplicate_genes_in_pair": duplicate_genes_in_pair,
        "repeated_pair_blocks": repeated_pair_blocks,
        "invalid_numeric_rows_by_column": dict(invalid_numeric),
        "balanced_target_fraction": len(shared_targets) / max(1, len(set.union(*target_by_line.values()))),
        "qualification": "Structural audit only; no response-based target selection and no model evaluation.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"saved {args.output}; {result['n_targets_shared_across_all_lines']} "
        f"shared targets across {result['n_cell_lines']} lines"
    )


if __name__ == "__main__":
    main()
