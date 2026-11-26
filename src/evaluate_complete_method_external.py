"""Evaluate the frozen paper method, not a replacement completion variant.

Jiang/Feng branch routing depends only on primary-response availability.
GPSAdb uses the actual five-seed paper prediction archive, including refinement.
Existing external labels and frozen MLP completions are reused without tuning.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from balanced_loco import balanced_tensor, _control_design
from benchmark import load_dataset as load_original_dataset
from canonical_external_inputs import load_dataset
from cross_fitted_branch_calibration_loco import anchored_transport_components, load_transport_selection
from evaluate_external_harmonization import coordinates
from four_source_external_validation import fit_bundle
from feng_joint_ood_donor_prior import condition_metrics, perturbation_block_bootstrap
from gpsadb_external_validation import formal_evaluate_panel
from innovation2_prior_feasibility import load_prior
from apply_response_manifold_joint_ood import prediction_protection_mask
from source_response_manifold_filter_loco import (
    fit_response_manifold, project_response, protected_response_mask, selective_filter,
)

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / "artifacts/external_harmonization_20261101"
METRICS = ("systema", "pearson", "rmse", "deg_auprc")


def summarize(truth, predictions, repeats, seed):
    macro, by_context, scores = {}, {}, {}
    for name, prediction in predictions.items():
        assert prediction.shape == truth.shape and np.isfinite(prediction).all()
        rows = [condition_metrics(y, p, y.mean(axis=0, keepdims=True), .25)
                for y, p in zip(truth, prediction)]
        macro[name] = {key: float(np.nanmean([r[key] for r in rows])) for key in METRICS}
        by_context[name] = [{key: r[key] for key in METRICS} for r in rows]
        scores[name] = np.stack([r["systema_rows"] for r in rows])
    return dict(macro=macro, by_context=by_context, paired_systema={
        name: perturbation_block_bootstrap(scores["full_method"]-value, repeats, seed)
        for name, value in scores.items() if name != "full_method"})


def run(args):
    if args.output.exists() and args.stage != "gpsadb":
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=args.stage == "gpsadb")
    main = load_dataset(ROOT / "artifacts/four_context/effects_complete_v1.npz")
    source_contexts, source_perts, source_truth = balanced_tensor(main)
    prior_perts, _ = load_prior(ROOT / "external/depmap/matched_profiles_with_jiang_v2.npz")
    fit_ids = [j for j, name in enumerate(source_perts) if name in set(prior_perts)]
    source_truth = source_truth[:, fit_ids]
    source_perts = [source_perts[j] for j in fit_ids]
    assert len(source_perts) == 1206
    control_lookup = dict(zip(main.control_contexts, main.controls))
    source_controls = np.stack([control_lookup[c] for c in source_contexts])
    source_genes = main.genes.astype(str).tolist()
    with np.load(PREVIOUS / "mlp_canonical/completed_primary_responses.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["source_contexts"], source_contexts)
        np.testing.assert_array_equal(data["genes"], source_genes)
        completion_names = data["perturbations"].astype(str).tolist()
        completed = data["completed"].astype(float)

    feng = load_dataset(ROOT / "artifacts/feng2026/effects_balanced_279x19x2000_v1.npz")
    fc, fp, fy = balanced_tensor(feng)
    fg = feng.genes.astype(str).tolist()
    fa = {c: dict(zip(fg, feng.controls[list(feng.control_contexts).index(c)])) for c in fc}
    jiang_dir = PREVIOUS / "jiang_mean_log_canonical"
    manifest = json.loads((jiang_dir / "manifest.json").read_text())
    frame = pd.read_csv(jiang_dir / "means.tsv.gz", sep="\t", index_col=0)
    jc = manifest["contexts"]
    jg = frame.index.astype(str).tolist()
    jp = (ROOT / "artifacts/direct_external_20261101/jiang58_perturbations.txt").read_text().split()
    jy = np.clip(np.stack([np.stack([frame[f"{c}|{p}"].to_numpy()-frame[f"{c}|NT"].to_numpy()
                                     for p in jp]) for c in jc]), -5, 5)
    ja = {c: frame[f"{c}|NT"].to_dict() for c in jc}
    panels = dict(feng=(fc, fp, fy, fg, fa), jiang=(jc, jp, jy, jg, ja))
    bundle_cache, pooled_cache, reports = {}, {}, {}
    if args.stage == "gpsadb":
        panels = {}
        for label in ("feng", "jiang"):
            reports[label] = json.loads((args.output / f"{label}_full.json").read_text())

    for label, (contexts, perts, values, genes, controls) in panels.items():
        tested = sorted(set(perts) & set(prior_perts))
        observed = np.array([p in source_perts for p in tested])
        available_genes = set(genes)
        common = [g for g in source_genes if g in available_genes]
        mg = [source_genes.index(g) for g in common]
        eg = [genes.index(g) for g in common]
        ei = [list(perts).index(p) for p in tested]
        truth = values[:, ei][:, :, eg].astype(float)
        predictions = {m: [] for m in ("full_method", "copy_or_pooled", "ridge_or_pooled")}
        audits = []
        oi = np.flatnonzero(observed)
        ui = np.flatnonzero(~observed)
        mi = [source_perts.index(tested[j]) for j in oi]
        ci = [completion_names.index(tested[j]) for j in ui]
        for context in contexts:
            sources = tuple(j for j, c in enumerate(source_contexts) if c.upper() != context.upper())
            if sources not in bundle_cache:
                bundle_cache[sources] = fit_bundle(source_truth[list(sources)], source_controls[list(sources)], args.seed)
                pooled_path = PREVIOUS / f"mlp_canonical/pooled_sources_{'_'.join(map(str,sources))}.npz"
                with np.load(pooled_path, allow_pickle=False) as data:
                    np.testing.assert_array_equal(data["genes"], source_genes)
                    pooled_cache[sources] = (data["perturbations"].astype(str).tolist(), data["prediction"].astype(float))
            bundle = bundle_cache[sources]
            target_control = np.array([controls[context].get(g, np.nan) for g in source_genes])
            h, ht = coordinates(source_controls[list(sources)], target_control, np.isfinite(target_control), "native")
            rs = source_truth[list(sources)][:, mi]
            anchor = rs.mean(axis=0)
            z = (rs-anchor) @ bundle["departure_basis"].T
            slopes = np.linalg.lstsq(h, z.reshape(len(sources), -1), rcond=None)[0]
            candidate = anchor + (ht @ slopes).reshape(len(oi), -1) @ bundle["departure_basis"]
            observed_full = selective_filter(candidate, project_response(candidate, bundle["response_mean"], bundle["response_basis"]),
                                              protected_response_mask(rs, 20), .25)
            measured_ridge = (np.r_[1., ht] @ bundle["ridge"]).reshape(len(source_perts), -1)[mi]
            constructed = completed[list(sources)][:, ci]
            x = np.c_[np.ones(len(sources)), h]
            penalty = np.eye(x.shape[1]); penalty[0, 0] = 0
            coefficient = np.linalg.solve(x.T @ x + bundle["alpha"] * penalty,
                                          x.T @ constructed.reshape(len(sources), -1))
            candidate = (np.r_[1., ht] @ coefficient).reshape(len(ui), -1)
            unseen_full = selective_filter(candidate, project_response(candidate, bundle["response_mean"], bundle["response_basis"]),
                                            prediction_protection_mask(candidate, 20), .25)
            pool_names, pool_values = pooled_cache[sources]
            pool = pool_values[[pool_names.index(tested[j]) for j in ui]]
            full = np.empty((len(tested), len(source_genes)))
            copy_ref = np.empty_like(full); ridge_ref = np.empty_like(full)
            full[oi] = observed_full; full[ui] = unseen_full
            copy_ref[oi] = anchor; copy_ref[ui] = pool
            ridge_ref[oi] = measured_ridge; ridge_ref[ui] = pool
            for name, pred in dict(full_method=full, copy_or_pooled=copy_ref, ridge_or_pooled=ridge_ref).items():
                predictions[name].append(pred[:, mg].astype(np.float32))
            audits.append(dict(target=context, source_contexts=[source_contexts[j] for j in sources],
                               source_training_perturbations=len(source_perts), alpha=bundle["alpha"],
                               target_control_genes=int(np.isfinite(target_control).sum())))
        predictions = {name: np.stack(v) for name, v in predictions.items()}
        report = dict(dataset=label, method="paper MLP completion / anchored low-rank transport / selective refinement",
                      method_replaced_by_kernel=False, n_contexts=len(contexts), n_perturbations=len(tested),
                      n_genes=len(common), n_observed=int(observed.sum()), n_unseen=int((~observed).sum()),
                      input_audit=audits, target_perturbations_used_for_fitting=False,
                      routing="measured source responses if available; otherwise frozen DepMap MLP completion",
                      reference="recomputed on full covered external perturbation panel; evaluator-only",
                      point_prediction_seeds=1, departure_rank=8, rho=1., response_rank=64,
                      protected_top_k=20, shrinkage=.25,
                      **summarize(truth, predictions, args.bootstrap, args.seed))
        report["branch_results"] = {
            route: summarize(truth[:, mask], {m: p[:, mask] for m, p in predictions.items()}, args.bootstrap, args.seed)
            for route, mask in dict(source_observed=observed, response_unseen=~observed).items()}
        if label == "jiang":
            keep = np.array([all(manifest["condition_cells"].get(f"{c}|{p}", 0) >= 30 for c in contexts) for p in tested])
            report["qc_sensitivity"] = dict(n_perturbations=int(keep.sum()),
                **summarize(truth[:, keep], {m: p[:, keep] for m, p in predictions.items()}, args.bootstrap, args.seed))
        np.savez_compressed(args.output / f"{label}_full_predictions.npz", contexts=np.asarray(contexts),
                            perturbations=np.asarray(tested), genes=np.asarray(common), truth=truth.astype(np.float32),
                            source_observed=observed, **predictions)
        (args.output / f"{label}_full.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        reports[label] = report
        print(label, json.dumps(report["macro"]), flush=True)

    # Recover outputs for all 1,264 source-observed perturbations, including those
    # absent from the descriptor-covered SOTA intersection. No new tuning occurs.
    # The shared 1,206 outputs must reproduce the frozen paper ensemble.
    ensemble_path = ROOT / "artifacts/source_response_manifold_filter_20261030/selective_multiseed_ensemble.npz"
    original = load_original_dataset(ROOT / "artifacts/four_context/effects_complete_v1.npz")
    gc, gp, gy = balanced_tensor(original)
    model_dir = ROOT / "artifacts/source_response_manifold_filter_20261030"
    gps_by_seed = []
    replay_audit = []
    for seed in range(20260924, 20260929):
        settings = json.loads((model_dir / f"seed{seed}_selective.json").read_text())
        transport_settings = load_transport_selection(ROOT / f"artifacts/controlled_ablation_20261021/seed{seed}.json")
        seed_pred = []
        for t, context in enumerate(gc):
            src = [j for j in range(len(gc)) if j != t]
            cfg = settings["decisions"][t]["selected"]
            assert cfg["target_context"] == context
            tr = transport_settings[context]
            design, _ = _control_design(original, gc, src)
            anchor, departure = anchored_transport_components(gy, design, src, t, int(tr["gene_rank"]),
                                                             float(tr["rho"]), seed+10000+t)
            current = anchor + departure
            mean, basis = fit_response_manifold(gy[src], int(cfg["response_rank"]), seed+50000+t+int(cfg["response_rank"]))
            final = selective_filter(current, project_response(current, mean, basis),
                                     protected_response_mask(gy[src], int(cfg["protected_top_k"])), float(cfg["shrinkage"]))
            seed_pred.append(final.astype(np.float32))
            replay_audit.append(dict(seed=seed, target=context, departure_rank=int(tr["gene_rank"]),
                                     rho=float(tr["rho"]), response_rank=int(cfg["response_rank"])))
        seed_pred = np.stack(seed_pred)
        with np.load(model_dir / f"seed{seed}_selective.npz", allow_pickle=False) as frozen:
            idx = [list(gp).index(p) for p in frozen["perturbations"]]
            np.testing.assert_array_equal(frozen["contexts"], gc)
            np.testing.assert_array_equal(frozen["genes"], original.genes)
            np.testing.assert_allclose(seed_pred[:, idx], frozen["manifold_filtered"], atol=2e-6, rtol=1e-5)
        gps_by_seed.append(seed_pred)
        print(f"GPSAdb full-model replay seed={seed}: frozen 1206 predictions verified", flush=True)
    gps_ours = np.mean(np.stack(gps_by_seed).astype(float), axis=0)
    gps_axes = dict(contexts=np.asarray(gc), perturbations=np.asarray(gp), genes=original.genes)
    with np.load(ensemble_path, allow_pickle=False) as frozen:
        idx = [list(gp).index(p) for p in frozen["perturbations"]]
        np.testing.assert_allclose(gps_ours[:, idx], frozen["manifold_filtered"], atol=2e-6, rtol=1e-5)
    gps_predictions = args.output / "gpsadb_predictions"
    gps_predictions.mkdir(exist_ok=True)
    np.savez_compressed(gps_predictions / "full_method.npz", **gps_axes, predicted_effects=gps_ours)
    gps_models = [f"full_method={gps_predictions / 'full_method.npz'}"]
    ridge_path = ROOT / "artifacts/controlled_ablation_20261021/balanced_ridge.npz"
    with np.load(ridge_path, allow_pickle=False) as data:
        for axis, target_axis in gps_axes.items(): np.testing.assert_array_equal(data[axis], target_axis)
    copy_values = np.stack([gy[[j for j in range(len(gc)) if j != t]].mean(axis=0) for t in range(len(gc))])
    copy_path = gps_predictions / "source_copy.npz"
    np.savez_compressed(copy_path, **gps_axes, predicted_effects=copy_values)
    gps_models.extend([f"ridge={ridge_path}", f"source_copy={copy_path}"])
    gps_root = ROOT / "external/gpsadb/2026.10.22/formal_external_validation_20261029"
    formal_evaluate_panel(SimpleNamespace(
        manifest=gps_root / "formal_manifest.csv", deseq=gps_root / "deseq2", qc=None,
        predictions=gps_models, output=args.output / "gpsadb_full", primary_model="full_method",
        comparators=["ridge", "source_copy"], top_ks=[50, 100, 200],
        source_effects=ROOT / "artifacts/four_context/effects_complete_v1.npz", source_top_ks=[20, 50, 100, 200],
        bootstrap_top_k=100, min_overlap=1500, bootstrap_replicates=args.gps_bootstrap, bootstrap_seed=args.seed))
    reports["gpsadb"] = dict(full_method_archive=str(ensemble_path), ensemble_seeds=5,
                              frozen_1206_predictions_reproduced=True, replay_settings=replay_audit,
                              target_bulk_responses_used_for_fitting=False,
                              output=str(args.output / "gpsadb_full"), interpretation="cross-assay, not a new-cell-line task")
    (args.output / "complete.json").write_text(json.dumps(dict(status="complete", datasets=list(reports),
        source_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        protocols={k: {x: v for x, v in r.items() if x not in ("macro", "by_context", "branch_results", "paired_systema", "qc_sensitivity")}
                   for k, r in reports.items()}), indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261101)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--gps-bootstrap", type=int, default=20000)
    parser.add_argument("--stage", choices=["all", "gpsadb"], default="all")
    run(parser.parse_args())
