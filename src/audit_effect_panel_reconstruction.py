"""Reconstruct the frozen four-context effect panel and audit exact equality."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmark import from_moments, restrict_dataset, save_dataset


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--moments-dir", type=Path, required=True)
    parser.add_argument("--frozen-panel", type=Path, required=True)
    parser.add_argument("--reconstructed-panel", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()

    contexts = ("K562", "RPE1", "HepG2", "Jurkat")
    moment_paths = {
        context: args.moments_dir / f"{context.lower()}.npz" for context in contexts
    }
    input_scales = {}
    for context, path in moment_paths.items():
        with np.load(path, allow_pickle=False) as data:
            input_scales[context] = str(data["input_scale"])

    dataset = from_moments(
        [f"{context}={moment_paths[context]}" for context in contexts],
        control="control",
        pseudocount=1.0,  # Ignored for log1p_mean_delta; retained for API completeness.
        clip=5.0,
        min_cells=30,
        input_scale="log1p_mean_delta",
    )
    dataset = restrict_dataset(dataset, top_control_genes=2000, strict_shared=True)
    args.reconstructed_panel.parent.mkdir(parents=True, exist_ok=True)
    save_dataset(dataset, args.reconstructed_panel)

    comparisons = {}
    exact = True
    with np.load(args.frozen_panel, allow_pickle=False) as frozen, np.load(
        args.reconstructed_panel, allow_pickle=False
    ) as reconstructed:
        keys_match = frozen.files == reconstructed.files
        exact &= keys_match
        for key in frozen.files:
            observed = np.asarray(frozen[key])
            rebuilt = np.asarray(reconstructed[key])
            equal = bool(np.array_equal(observed, rebuilt))
            exact &= equal
            comparisons[key] = {
                "exact_equal": equal,
                "frozen_shape": list(observed.shape),
                "reconstructed_shape": list(rebuilt.shape),
                "max_absolute_error": (
                    float(np.max(np.abs(observed - rebuilt)))
                    if observed.dtype.kind in "fiu"
                    and observed.shape == rebuilt.shape
                    and observed.size
                    else None
                ),
            }

    report = {
        "status": "exact_reconstruction_confirmed" if exact else "mismatch",
        "exact_all_arrays": exact,
        "preprocessing_contract": {
            "input_scale_in_moment_files": input_scales,
            "effect_definition": "condition mean log1p-normalized expression minus matched control mean",
            "control_label": "control",
            "minimum_cells_per_condition": 30,
            "effect_clip": [-5.0, 5.0],
            "pseudocount_used": False,
            "gene_axis": "top 2000 common genes ranked by mean control expression",
            "condition_axis": "perturbations shared across all four contexts",
        },
        "frozen_panel": str(args.frozen_panel),
        "frozen_panel_sha256": sha256(args.frozen_panel),
        "reconstructed_panel": str(args.reconstructed_panel),
        "reconstructed_panel_sha256": sha256(args.reconstructed_panel),
        "arrays": comparisons,
    }
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not exact:
        raise SystemExit("reconstructed panel does not exactly match frozen panel")


if __name__ == "__main__":
    main()
