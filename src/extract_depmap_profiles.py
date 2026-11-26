"""Extract perturbation-gene dependency profiles from DepMap CRISPRGeneEffect.csv.

The original CSV has DepMap cell models as rows and genes as columns. This
script transposes only the perturbation genes required by local panels and
records coverage; it does not train a model or access perturbation outcomes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from benchmark import load_dataset


GENE_WITH_ENTREZ = re.compile(r"^(.+?)\s+\(\d+\)$")


def gene_symbol(header: str) -> str:
    match = GENE_WITH_ENTREZ.fullmatch(header.strip())
    return (match.group(1) if match else header.strip()).upper()


def extract(csv_path: Path, panels: list[Path], gene_lists: list[Path] | None = None) -> tuple[dict[str, np.ndarray], dict]:
    panel_targets = {
        str(path): {str(gene).upper() for gene in np.unique(load_dataset(path).perturbations)}
        for path in panels
    }
    for path in gene_lists or []:
        panel_targets[str(path)]={g.strip().upper() for g in path.read_text(encoding='utf-8-sig').splitlines() if g.strip()}
    if not panel_targets:
        raise ValueError('provide a response panel or a metadata-only gene list')
    wanted = set().union(*panel_targets.values())
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        matches: dict[str, int] = {}
        duplicates: list[str] = []
        for column, label in enumerate(header[1:], start=1):
            symbol = gene_symbol(label)
            if symbol not in wanted:
                continue
            if symbol in matches:
                duplicates.append(symbol)
            else:
                matches[symbol] = column
        if duplicates:
            raise ValueError(f"ambiguous duplicate DepMap gene symbols: {sorted(set(duplicates))[:10]}")
        genes = sorted(matches)
        columns = [matches[gene] for gene in genes]
        model_ids: list[str] = []
        profiles: list[list[float]] = []
        for line, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise ValueError(f"line {line}: expected {len(header)} fields, found {len(row)}")
            model_ids.append(row[0])
            profiles.append([float(row[column]) if row[column] else float("nan") for column in columns])
    if not profiles:
        raise ValueError("DepMap file has no model rows")
    values = np.asarray(profiles, dtype=np.float32).T
    values[~np.isfinite(values)] = np.nan
    finite_count = np.isfinite(values).sum(axis=1)
    keep = finite_count > 0
    dropped_all_missing = [gene for gene, included in zip(genes, keep) if not included]
    values = values[keep]
    genes = [gene for gene, included in zip(genes, keep) if included]
    # Missing DepMap model entries are filled from that gene's observed profile,
    # using only the external matrix and no perturbation-response outcomes.
    row_mean = np.nanmean(values, axis=1)
    missing = np.where(~np.isfinite(values))
    values[missing] = row_mean[missing[0]]
    payload = {
        "perturbations": np.asarray(genes),
        "profiles": values,
        "depmap_model_ids": np.asarray(model_ids),
    }
    digest = hashlib.sha256()
    with csv_path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    report = {
        "source_csv": str(csv_path),
        "source_sha256": digest.hexdigest().upper(),
        "release_quarter": "not established from the CSV file itself",
        "n_depmap_models": len(model_ids),
        "n_requested_perturbations": len(wanted),
        "n_covered_perturbations": len(genes),
        "coverage_fraction": len(genes) / len(wanted),
        "missing_perturbations": sorted(set(wanted) - set(genes)),
        "per_panel_coverage": {
            panel: {
                "requested": len(target_set),
                "covered": len(target_set & set(genes)),
            }
            for panel, target_set in panel_targets.items()
        },
        "all_missing_profiles_dropped": dropped_all_missing,
        "imputed_fraction_of_profile_values": len(missing[0]) / values.size,
        "panels": [str(path) for path in panels],
        "note": "This is external prior preprocessing only. PCA must be fitted in each source-training fold, never globally or on target response labels.",
    }
    return payload, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--panels", type=Path, nargs="+", default=[])
    parser.add_argument("--gene-lists", type=Path, nargs="+", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    payload, report = extract(args.csv, args.panels, args.gene_lists)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("n_depmap_models", "n_requested_perturbations", "n_covered_perturbations", "coverage_fraction")}, indent=2))


if __name__ == "__main__":
    main()
