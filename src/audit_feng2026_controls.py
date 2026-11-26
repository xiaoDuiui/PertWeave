"""Verify published wild-type expression is target-invariant per line/gene."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path


def audit(path: Path) -> dict[str, object]:
    reference: dict[tuple[str, str], str] = {}
    mismatches = 0
    examples = []
    rows = 0
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        header = next(handle).rstrip("\r\n").split("\t")
        expected = ["Target", "Expressed_Gene_Symbol", "Expressed_Gene_Ens_ID", "Cell_Line", "wt_expr", "lfc", "pval_adj"]
        if header != expected:
            raise ValueError(f"unexpected columns: {header}")
        for line in handle:
            fields = line.rstrip("\r\n").split("\t")
            key = (fields[3], fields[1])
            value = fields[4]
            previous = reference.setdefault(key, value)
            if previous != value:
                mismatches += 1
                if len(examples) < 10:
                    examples.append({"line": key[0], "gene": key[1], "first": previous, "other": value})
            rows += 1
    return {
        "rows_checked": rows,
        "line_gene_profiles": len(reference),
        "target_varying_wt_expr_rows": mismatches,
        "examples": examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"saved {args.output}: {result['target_varying_wt_expr_rows']} mismatches")


if __name__ == "__main__":
    main()
