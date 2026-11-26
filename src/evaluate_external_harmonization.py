"""Controlled, source-selected control harmonization with fixed response model."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from canonical_external_inputs import load_dataset
from balanced_loco import balanced_tensor
from innovation2_prior_feasibility import load_prior
from source_response_manifold_filter_loco import (
    fit_response_manifold, project_response, protected_response_mask, selective_filter,
)
from apply_response_manifold_joint_ood import prediction_protection_mask
from latent_gate import randomized_basis
from feng_joint_ood_donor_prior import condition_metrics, perturbation_block_bootstrap
from innovation2_double_unseen_matched import row_correlations

ROOT = Path(__file__).resolve().parents[1]


def coordinates(controls, target, available, representation):
    ids = np.arange(controls.shape[1]) if representation == "native" else np.flatnonzero(available)
    x = controls[:, ids].copy()
    v = target[ids].copy()
    v[~np.isfinite(v)] = x.mean(axis=0)[~np.isfinite(v)]
    if representation == "shared_rank":
        x = rankdata(x, axis=1)/x.shape[1]
        v = rankdata(v)/len(v)
    centre = x.mean(axis=0)
    _, singular, vt = np.linalg.svd(x-centre, full_matrices=False)
    rank = min(len(x)-1, int(np.sum(singular>1e-10)))
    basis = vt[:rank]
    h = (x-centre)@basis.T
    scale = np.maximum(h.std(axis=0),1e-12)
    return h/scale, ((v-centre)@basis.T)/scale


def response_model(source, seed):
    anchor = source.mean(axis=0)
    residual = source-anchor
    basis = randomized_basis(residual.reshape(-1,residual.shape[-1]),8,seed)
    mean, manifold = fit_response_manifold(source,64,seed+1)
    return anchor, basis, mean, manifold


def transport(source, controls, target, available, representation, model, mask=None):
    anchor,basis,mean,manifold = model
    h, ht = coordinates(controls,target,available,representation)
    latent = (source-anchor)@basis.T
    slope = np.linalg.lstsq(h,latent.reshape(len(source),-1),rcond=None)[0]
    pred = anchor+(ht@slope).reshape(anchor.shape[0],-1)@basis
    protection = protected_response_mask(source,20) if mask is None else prediction_protection_mask(pred,20)
    return selective_filter(pred,project_response(pred,mean,manifold),protection,.25)


def choose_representation(primary, controls, available, seed):
    candidates = ("native","shared_native","shared_rank")
    scores = {k:[] for k in candidates}
    for target in range(len(primary)):
        sources = [j for j in range(len(primary)) if j!=target]
        model = response_model(primary[sources],seed+target)
        truth = primary[target]
        ref = truth.mean(axis=0,keepdims=True)
        for representation in candidates:
            pred = transport(primary[sources],controls[sources],controls[target],available,representation,model)
            scores[representation].append(condition_metrics(truth,pred,ref,.25))
    macro = {r:{k:float(np.nanmean([x[k] for x in values]))
                for k in ("systema","pearson","rmse","deg_auprc")} for r,values in scores.items()}
    eligible = [r for r in candidates if macro[r]["deg_auprc"]>=macro["native"]["deg_auprc"]-1e-12]
    selected = max(eligible,key=lambda r:macro[r]["systema"])
    return selected,macro


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    primary = load_dataset(ROOT/"artifacts/four_context/effects_complete_v1.npz")
    contexts,perturbations,tensor = balanced_tensor(primary)
    prior,_ = load_prior(ROOT/"external/depmap/matched_profiles_with_jiang_v2.npz")
    ids = [j for j,p in enumerate(perturbations) if p in prior]
    tensor = tensor[:,ids]; perturbations=[perturbations[j] for j in ids]
    ctrl = dict(zip(primary.control_contexts,primary.controls))
    source_ctrl = np.stack([ctrl[c] for c in contexts])
    with np.load(ROOT/"artifacts/direct_external_20261101/unseen/completed_primary_responses.npz",allow_pickle=False) as cached:
        np.testing.assert_array_equal(contexts,cached["source_contexts"])
        completed_names = cached["perturbations"].astype(str).tolist()
        completed = cached["completed"].astype(float)
    if args.dataset=="feng":
        ext = load_dataset(ROOT/"artifacts/feng2026/effects_balanced_279x19x2000_v1.npz")
        ec,ep,truth = balanced_tensor(ext); genes=ext.genes.astype(str).tolist()
        external_controls = {c:dict(zip(genes,ext.controls[list(ext.control_contexts).index(c)])) for c in ec}
        perturbation_ids = sorted(set(ep)&set(prior))
        effect_source = "published adjusted LFC, unchanged"
    else:
        folder = ROOT/"artifacts/external_harmonization_20261101/jiang_mean_log_canonical"
        manifest = json.loads((folder/"manifest.json").read_text())
        frame = pd.read_csv(folder/"means.tsv.gz",sep="\t",index_col=0)
        genes = frame.index.astype(str).tolist()
        ec = manifest["contexts"]
        ep = (ROOT/"artifacts/direct_external_20261101/jiang58_perturbations.txt").read_text().split()
        external_controls = {c:frame[f"{c}|NT"].to_dict() for c in ec}
        # Metadata-only QC, same minimum cell count as primary benchmark.
        perturbation_ids = [p for p in ep if all(manifest["condition_cells"].get(f"{c}|{p}",0)>=30 for c in ec)]
        truth=np.stack([np.stack([frame[f"{c}|{p}"].to_numpy()-frame[f"{c}|NT"].to_numpy()
                                  for p in ep]) for c in ec])
        truth=np.clip(truth,-5,5)
        effect_source = "mean published cell-level log-normalized expression minus NT, clipped [-5,5]"
    seen = np.array([p in perturbations for p in perturbation_ids])
    shared = [g for g in primary.genes if g in genes]
    mg = [list(primary.genes).index(g) for g in shared]
    eg = [genes.index(g) for g in shared]
    ei = [ep.index(p) for p in perturbation_ids]
    bundle_cache={}
    row_metrics=[]; rows_by_method={}; pred_by_method={}; audits=[]
    for ci,context in enumerate(ec):
        src=tuple(j for j,c in enumerate(contexts) if c.upper()!=context.upper())
        control=np.array([external_controls[context].get(g,np.nan) for g in primary.genes])
        available=np.isfinite(control)
        key=(src,tuple(available))
        if key not in bundle_cache:
            selected,inner=choose_representation(tensor[list(src)],source_ctrl[list(src)],available,args.seed)
            model=response_model(tensor[list(src)],args.seed)
            bundle_cache[key]=(selected,inner,model)
            print(context,"source-selected",selected,flush=True)
        selected,inner,model=bundle_cache[key]
        real_or_completed = np.stack([
            tensor[list(src),perturbations.index(p)] if p in perturbations
            else completed[list(src),completed_names.index(p)]
            for p in perturbation_ids
        ],axis=1)
        anchor = real_or_completed.mean(axis=0)
        predictions={"source_mean":anchor}
        for representation in ("native","shared_native","shared_rank"):
            # Observed branch uses low-rank transport; unseen uses Ridge as implemented.
            pred=transport(real_or_completed,source_ctrl[list(src)],control,available,representation,
                           (anchor,model[1],model[2],model[3]))
            if (~seen).any():
                h,ht=coordinates(source_ctrl[list(src)],control,available,representation)
                # Select alpha using primary measured responses only, same as prior baseline.
                alpha_scores={}
                for alpha in (1e-4,.01,1.,100.):
                    values=[]
                    for pseudo in range(len(src)):
                        ins=[j for j in range(len(src)) if j!=pseudo]
                        hp,htp=coordinates(source_ctrl[list(src)][ins],source_ctrl[list(src)][pseudo],available,representation)
                        x=np.c_[np.ones(len(ins)),hp]; d=np.eye(x.shape[1]);d[0,0]=0
                        source=tensor[list(src)][ins]
                        w=np.linalg.solve(x.T@x+alpha*d,x.T@source.reshape(len(ins),-1))
                        candidate=(np.r_[1.,htp]@w).reshape(source.shape[1:])
                        y=tensor[src[pseudo]]
                        ref=y.mean(axis=0,keepdims=True)
                        values.append(float(np.mean(row_correlations(y-ref,candidate-ref))))
                    alpha_scores[alpha]=float(np.mean(values))
                alpha=max(alpha_scores,key=alpha_scores.get)
                x=np.c_[np.ones(len(src)),h];d=np.eye(x.shape[1]);d[0,0]=0
                w=np.linalg.solve(x.T@x+alpha*d,x.T@real_or_completed[:,~seen].reshape(len(src),-1))
                unseen_pred=(np.r_[1.,ht]@w).reshape((~seen).sum(),-1)
                pred[~seen]=selective_filter(
                    unseen_pred,project_response(unseen_pred,model[2],model[3]),
                    prediction_protection_mask(unseen_pred,20),.25)
            predictions[representation]=pred
        predictions["source_selected"]=predictions[selected]
        y=truth[ci,ei][:,eg]
        for method,prediction in predictions.items():
            pred=prediction[:,mg]
            met=condition_metrics(y,pred,y.mean(axis=0,keepdims=True),.25)
            rows_by_method.setdefault(method,[]).append(met["systema_rows"])
            pred_by_method.setdefault(method,[]).append(pred.astype(np.float32))
            row_metrics.append(dict(context=context,method=method,**{k:met[k] for k in ("systema","pearson","rmse","deg_auprc")}))
        audits.append(dict(context=context,source_selected=selected,source_validation=inner,
                           control_genes_available=int(available.sum())))
    macro={m:{k:float(np.nanmean([v[k] for v in row_metrics if v["method"]==m]))
              for k in ("systema","pearson","rmse","deg_auprc")} for m in pred_by_method}
    paired={m:perturbation_block_bootstrap(
        np.stack(rows_by_method["source_selected"])-np.stack(rows_by_method[m]),10000,args.seed)
        for m in ("native","source_mean")}
    payload=dict(dataset=args.dataset,n_contexts=len(ec),n_perturbations=len(ei),
                 n_observed=int(seen.sum()),n_unseen=int((~seen).sum()),n_genes=len(shared),
                 effect_source=effect_source,selection_uses_external_response=False,
                 candidate_results_descriptive_only=True,macro=macro,paired_systema=paired,
                 by_context=row_metrics,input_audit=audits)
    (args.output/"results.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
    np.savez_compressed(args.output/"predictions.npz",contexts=np.asarray(ec),
                        perturbations=np.asarray(perturbation_ids),genes=np.asarray(shared),
                        truth=truth[:,ei][:,:,eg].astype(np.float32),**{m:np.stack(v) for m,v in pred_by_method.items()})
    print(json.dumps(dict(macro=macro,paired_systema=paired),indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=["feng","jiang"],required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=20261101)
    run(p.parse_args())
