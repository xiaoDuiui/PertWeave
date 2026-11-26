"""Direct complete-model transfer: primary four contexts -> external responses.

All response geometry is fitted on the primary panel. External responses are
passed only to evaluation. Missing control genes are imputed by source means;
predictions remain on the original 2000-gene axis before intersected scoring.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from canonical_external_inputs import load_dataset
from balanced_loco import balanced_tensor
from feng_joint_ood_donor_prior import condition_metrics, perturbation_block_bootstrap
from innovation2_prior_feasibility import load_prior
from jiang_source_defined_loco import load_pseudobulk_profiles
from latent_gate import randomized_basis
from source_response_manifold_filter_loco import (
    fit_response_manifold, project_response, protected_response_mask, selective_filter,
)


def fit_bundle(responses, controls, seed):
    centre = controls.mean(axis=0)
    _, singular, vt = np.linalg.svd(controls-centre, full_matrices=False)
    rank = min(len(controls)-1, int(np.sum(singular > 1e-10)))
    axes = vt[:rank]
    coords = (controls-centre) @ axes.T
    scale = np.maximum(coords.std(axis=0), 1e-12)
    h = coords / scale
    anchor = responses.mean(axis=0)
    residual = responses-anchor
    basis = randomized_basis(residual.reshape(-1, residual.shape[-1]), 8, seed)
    slopes = np.linalg.lstsq(
        h, (residual @ basis.T).reshape(len(responses), -1), rcond=None
    )[0]
    response_mean, response_basis = fit_response_manifold(responses, 64, seed+1)
    # Ridge penalty selected in primary-source-only LOCO.
    losses = {}
    for alpha in (1e-4, .01, 1., 100.):
        scores = []
        for target in range(len(controls)):
            src = [j for j in range(len(controls)) if j != target]
            a = controls[src]
            mean = a.mean(axis=0)
            _, _, v = np.linalg.svd(a-mean, full_matrices=False)
            c = (controls-mean) @ v[:len(src)-1].T
            c /= np.maximum(c[src].std(axis=0), 1e-12)
            x = np.c_[np.ones(len(controls)), c]
            penalty = np.eye(x.shape[1]); penalty[0, 0] = 0
            w = np.linalg.solve(x[src].T@x[src]+alpha*penalty,
                                x[src].T@responses[src].reshape(len(src), -1))
            pred = (x[target]@w).reshape(responses.shape[1:])
            ref = responses[target].mean(axis=0, keepdims=True)
            scores.append(condition_metrics(responses[target], pred, ref, .25)["systema"])
        losses[alpha] = float(np.mean(scores))
    alpha = max(losses, key=losses.get)
    x = np.c_[np.ones(len(controls)), h]
    penalty = np.eye(x.shape[1]); penalty[0, 0] = 0
    ridge = np.linalg.solve(x.T@x+alpha*penalty,
                           x.T@responses.reshape(len(controls), -1))
    return dict(control_mean=centre, axes=axes, scale=scale, anchor=anchor,
                departure_basis=basis, slopes=slopes, response_mean=response_mean,
                response_basis=response_basis, ridge=ridge, alpha=alpha,
                protection=protected_response_mask(responses, 20))


def run(args):
    root = Path(__file__).resolve().parents[1]
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    main = load_dataset(root/"artifacts/four_context/effects_complete_v1.npz")
    main_contexts, main_perts, main_tensor = balanced_tensor(main)
    prior_names, _ = load_prior(root/"external/depmap/matched_profiles_with_jiang_v2.npz")
    covered = set(prior_names)
    training_ids = [j for j, p in enumerate(main_perts) if p in covered]
    main_tensor = main_tensor[:, training_ids]
    main_perts = [main_perts[j] for j in training_ids]
    control_lookup = dict(zip(main.control_contexts.astype(str), main.controls))
    main_controls = np.stack([control_lookup[c] for c in main_contexts])
    if args.dataset == "feng":
        ext = load_dataset(root/"artifacts/feng2026/effects_balanced_279x19x2000_v1.npz")
        contexts, perts, truth = balanced_tensor(ext)
        genes = ext.genes.astype(str)
        controls = {c: dict(zip(genes, ext.controls[list(ext.control_contexts).index(c)]))
                    for c in contexts}
    else:
        folder = root/"artifacts/supplementary_extensions_20261031/jiang58_source_defined_20261101_predictions"
        files = sorted(folder.glob("*_frozen_selective.npz"))
        contexts = [p.name.split("_frozen_selective")[0] for p in files]
        panels = [np.load(p, allow_pickle=False) for p in files]
        perts = panels[0]["perturbations"].astype(str).tolist()
        genes = panels[0]["genes"].astype(str)
        truth = np.stack([p["truth"] for p in panels])
        controls, _ = load_pseudobulk_profiles(
            root/"artifacts/jiang2025/ifng_same_study_nt_controls_log1p_cpm.tsv.gz", contexts)
    selected = sorted(set(main_perts) & set(perts) & covered)
    mi = np.array([main_perts.index(p) for p in selected])
    ei = np.array([list(perts).index(p) for p in selected])
    shared_genes = [g for g in main.genes if g in set(genes)]
    mg = np.array([list(main.genes).index(g) for g in shared_genes])
    eg = np.array([list(genes).index(g) for g in shared_genes])
    bundle_cache = {}
    rows, sysrows, predictions, audits = [], {}, {}, []
    for ci, context in enumerate(contexts):
        # Same cell line in a different study is not an unseen context.
        source_ids = tuple(j for j, c in enumerate(main_contexts) if c.upper() != context.upper())
        if source_ids not in bundle_cache:
            bundle_cache[source_ids] = fit_bundle(
                main_tensor[list(source_ids)], main_controls[list(source_ids)], args.seed
            )
        b = bundle_cache[source_ids]
        a = np.array([controls[context].get(g, np.nan) for g in main.genes])
        present = np.isfinite(a)
        a[~present] = b["control_mean"][~present]
        h = ((a-b["control_mean"]) @ b["axes"].T) / b["scale"]
        departure = (h@b["slopes"]).reshape(len(main_perts), -1) @ b["departure_basis"]
        transport = b["anchor"] + departure
        final = selective_filter(
            transport, project_response(transport, b["response_mean"], b["response_basis"]),
            b["protection"], .25
        )
        ridge = (np.r_[1., h]@b["ridge"]).reshape(len(main_perts), -1)
        methods = dict(source_copy=b["anchor"], ridge=ridge, transport=transport, complete=final)
        y = truth[ci, ei][:, eg]
        for method, full_pred in methods.items():
            pred = full_pred[mi][:, mg]
            ref = y.mean(axis=0, keepdims=True)
            metrics = condition_metrics(y, pred, ref, .25)
            rows.append(dict(context=context, method=method,
                             **{k: metrics[k] for k in ("systema", "pearson", "rmse", "deg_auprc")}))
            sysrows.setdefault(method, []).append(metrics["systema_rows"])
            predictions.setdefault(method, []).append(pred.astype(np.float32))
        audits.append(dict(context=context, sources=[main_contexts[j] for j in source_ids],
                           control_genes_available=int(present.sum()), control_genes_total=len(a),
                           context_coordinate_norm=float(np.linalg.norm(h)), ridge_alpha=b["alpha"]))
        print(context, "complete", flush=True)
    macro = {m: {k: float(np.nanmean([r[k] for r in rows if r["method"] == m]))
                 for k in ("systema", "pearson", "rmse", "deg_auprc")}
             for m in sysrows}
    paired = {m: perturbation_block_bootstrap(
        np.stack(sysrows["complete"])-np.stack(sysrows[m]), 10000, args.seed
    ) for m in ("source_copy", "ridge", "transport")}
    report = dict(task="primary-four-context direct external transfer; source-observed",
                  dataset=args.dataset, perturbations=selected, n_perturbations=len(selected),
                  n_evaluation_genes=len(shared_genes), n_contexts=len(contexts),
                  source_response_genes=len(main.genes), macro=macro, paired_systema=paired,
                  protocol=dict(external_response_used_for_fitting=False,
                                external_response_used_for_selection=False,
                                external_controls_only_for_inference=True,
                                response_geometry_fitted_on_full_primary_gene_axis=True,
                                missing_control_gene_rule="source-control gene mean",
                                frozen="rank8/rho1/response-rank64/top20/shrinkage.25",
                                rmse_scale_warning="native effects differ across assays; no external calibration",
                                systema_reference="evaluation subset only; diagnostic for five-perturbation Jiang"),
                  input_audit=audits, by_context=rows)
    (args.output/"results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.output/"by_context.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    np.savez_compressed(args.output/"predictions.npz", contexts=np.asarray(contexts),
                        perturbations=np.asarray(selected), genes=np.asarray(shared_genes),
                        truth=truth[:, ei][:, :, eg].astype(np.float32),
                        **{m: np.stack(v) for m, v in predictions.items()})
    print(json.dumps(dict(macro=macro, paired_systema=paired), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["feng", "jiang"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261101)
    run(p.parse_args())
