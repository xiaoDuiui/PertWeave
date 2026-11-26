"""Native within-study C-OOD of the complete paper predictor.

This is distinct from fitting on the primary four cell lines and transferring
across studies. All tested perturbations have allowed source measurements.
The outer unit is cell line for Jiang and entire donor for Feng.
Primary model settings are fixed; only the baseline context penalty is selected
inside allowed source groups. This is a fixed-configuration first-pass audit,
not a claim of fully nested native model hyperparameter optimization.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from balanced_loco import balanced_tensor, _control_design
from benchmark import EffectDataset, save_dataset
from canonical_external_inputs import load_dataset
from feng_donor_loco import donor_mapping
from feng_joint_ood_donor_prior import select_context_alpha_by_donor
from innovation2_double_unseen_matched import context_predict
from innovation2_prior_feasibility import load_prior
from latent_gate import randomized_basis
from source_response_manifold_filter_loco import (
    fit_response_manifold, project_response, protected_response_mask, selective_filter,
)
from evaluate_complete_method_external import summarize

ROOT = Path(__file__).resolve().parents[1]


def inputs(label):
    prior_names, _ = load_prior(ROOT / "external/depmap/matched_profiles_with_jiang_v2.npz")
    if label == "feng":
        dataset = load_dataset(ROOT / "artifacts/feng2026/effects_balanced_279x19x2000_v1.npz")
        contexts, perts, truth = balanced_tensor(dataset)
        selected = [i for i, p in enumerate(perts) if p in set(prior_names)]
        perts = [perts[i] for i in selected]
        truth = truth[:, selected]
        groups = donor_mapping(ROOT / "external/feng2026/00_raw_data_id_mapping.csv", contexts)
        cell_qc = "native published effects; effective cell counts not fully reconstructed"
    else:
        directory = ROOT / "artifacts/external_harmonization_20261101/jiang_mean_log_canonical"
        manifest = json.loads((directory / "manifest.json").read_text())
        frame = pd.read_csv(directory / "means.tsv.gz", sep="\t", index_col=0)
        contexts = manifest["contexts"]
        covered = (ROOT / "artifacts/direct_external_20261101/jiang58_perturbations.txt").read_text().split()
        perts = [p for p in covered if all(manifest["condition_cells"].get(f"{c}|{p}", 0) >= 30 for c in contexts)]
        assert len(perts) == 55
        truth = np.clip(np.stack([np.stack([frame[f"{c}|{p}"].to_numpy()-frame[f"{c}|NT"].to_numpy()
                                            for p in perts]) for c in contexts]), -5, 5)
        controls = np.stack([frame[f"{c}|NT"].to_numpy() for c in contexts])
        dataset = EffectDataset(effects=truth.reshape(-1, truth.shape[-1]),
            contexts=np.repeat(contexts, len(perts)), perturbations=np.tile(perts, len(contexts)),
            genes=frame.index.to_numpy(dtype=str), controls=controls, control_contexts=np.asarray(contexts))
        groups = {c: c for c in contexts}
        cell_qc = ">=30 cells in every context, fixed metadata criterion; 55/58 covered perturbations"
    dataset = replace(dataset, effects=truth.reshape(-1, truth.shape[-1]),
        contexts=np.repeat(contexts, len(perts)), perturbations=np.tile(perts, len(contexts)))
    return dataset, list(contexts), list(perts), truth, groups, cell_qc


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    dataset, contexts, perts, truth, groups, cell_qc = inputs(args.dataset)
    save_dataset(dataset, args.output / "native_panel.npz")
    predictions = {m: np.empty_like(truth, dtype=np.float32) for m in ("full_method", "source_copy", "ridge")}
    folds = []
    for number, group in enumerate(sorted(set(groups.values()))):
        sources = [i for i, c in enumerate(contexts) if groups[c] != group]
        targets = [i for i, c in enumerate(contexts) if groups[c] == group]
        assert not set(sources) & set(targets)
        assert len(sources) >= 2
        train_perts = np.arange(len(perts))
        alpha, _, _ = select_context_alpha_by_donor(dataset, contexts, truth, sources, groups,
            train_perts, [1e-4, .01, 1., 100.], [1.])
        design, _ = _control_design(dataset, contexts, sources)
        source = truth[sources]
        anchor = source.mean(axis=0)
        departures = source-anchor
        basis = randomized_basis(departures.reshape(-1, truth.shape[-1]), 8, args.seed+number)
        z = departures @ basis.T
        slope = np.linalg.lstsq(design[sources, 1:], z.reshape(len(sources), -1), rcond=None)[0]
        mean, manifold = fit_response_manifold(source, 64, args.seed+10000+number)
        mask = protected_response_mask(source, 20)
        for target in targets:
            candidate = anchor+(design[target, 1:] @ slope).reshape(len(perts), -1) @ basis
            full = selective_filter(candidate, project_response(candidate, mean, manifold), mask, .25)
            predictions["full_method"][target] = full
            predictions["source_copy"][target] = anchor
            predictions["ridge"][target] = context_predict(dataset, contexts, sources, target, source, alpha)
        folds.append(dict(outer_group=group, sources=[contexts[i] for i in sources],
            targets=[contexts[i] for i in targets], alpha=alpha, n_source_perturbations=len(perts),
            context_rank=design.shape[1]-1))
        print(f"{args.dataset}: held-out group {group} complete", flush=True)
    report = dict(task="within-dataset unseen context; source-observed perturbations",
        dataset=args.dataset, n_contexts=len(contexts), n_outer_groups=len(folds),
        n_perturbations=len(perts), n_genes=truth.shape[-1], qc=cell_qc,
        source_dataset=args.dataset, primary_response_training_used=False,
        perturbation_seen_definition="measured in training contexts of this outer fold",
        target_response_used_for_training_or_selection=False,
        method="paper measured-response decomposition / low-rank transport / selective refinement",
        configuration="fixed primary settings: departure8/rho1/manifold64/top20/eta0.25; not native-tuned",
        folds=folds, **summarize(truth, predictions, args.bootstrap, args.seed))
    (args.output / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(args.output / "predictions.npz", contexts=np.asarray(contexts),
        perturbations=np.asarray(perts), genes=dataset.genes, truth=truth.astype(np.float32), **predictions)
    print(json.dumps(report["macro"], indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["jiang", "feng"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261101)
    p.add_argument("--bootstrap", type=int, default=10000)
    run(p.parse_args())
