"""Evaluate PertWeave with nested source-only transport selection.

Each inner source group is absent from its own basis, PLS geometry,
diagonal-coefficient and refinement-subspace fit.
Diagonal transport shares coefficients across perturbations, preserving the
source anchor but allowing gene-specific departures beyond a fixed SVD basis.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings
import hashlib

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression

from benchmark import load_dataset
from balanced_loco import balanced_tensor
from cross_fitted_branch_calibration_loco import load_common, load_transport_selection
from feng_donor_loco import donor_mapping
from innovation2_prior_feasibility import load_prior
from source_response_manifold_filter_loco import fit_response_manifold, project_response, protected_response_mask, selective_filter
from latent_gate import randomized_basis
from feng_joint_ood_donor_prior import condition_metrics, perturbation_block_bootstrap

ROOT=Path(__file__).resolve().parents[1]
KEYS=('systema','pearson','rmse','deg_auprc')


def simplex(v):
    u=np.sort(v)[::-1];c=np.cumsum(u)-1
    rho=np.flatnonzero(u-c/np.arange(1,len(u)+1)>0)[-1]
    return np.maximum(v-c[rho]/(rho+1),0)


def simplex_weights(h,ht,tau):
    a=h@h.T+tau*np.eye(len(h));b=h@ht+tau/len(h)
    step=1/max(np.linalg.eigvalsh(a)[-1],1e-12)
    w=np.full(len(h),1/len(h))
    for _ in range(300):
        z=simplex(w-step*(a@w-b))
        if np.linalg.norm(z-w)<1e-10:break
        w=z
    return w


def diagonal_coefficients(y,a,groups,alphas):
    """Fit two pooled coefficients per gene using leave-source-group examples."""
    g=y.shape[-1];sums=np.zeros((5,g));n=0
    for group in sorted(set(groups)):
        src=np.flatnonzero(np.asarray(groups)!=group)
        targets=np.flatnonzero(np.asarray(groups)==group)
        anchor=y[src].mean(axis=0);mean=a[src].mean(axis=0)
        for t in targets:
            d=(a[t]-mean)/(1+np.abs(mean));res=y[t]-anchor
            sums[0]+=len(anchor)*d*d
            sums[1]+=d*d*anchor.sum(axis=0)
            sums[2]+=d*d*(anchor*anchor).sum(axis=0)
            sums[3]+=d*res.sum(axis=0)
            sums[4]+=d*(anchor*res).sum(axis=0)
            n+=len(anchor)
    scale1=np.sqrt(np.maximum(sums[0]/n,1e-12));scale2=np.sqrt(np.maximum(sums[2]/n,1e-12))
    c11=sums[0]/scale1**2;c12=sums[1]/scale1/scale2;c22=sums[2]/scale2**2
    r1=sums[3]/scale1;r2=sums[4]/scale2
    result={}
    for alpha in alphas:
        aa=c11+alpha*n;bb=c22+alpha*n;det=np.maximum(aa*bb-c12*c12,1e-20)
        result[alpha]=((bb*r1-c12*r2)/det/scale1,(aa*r2-c12*r1)/det/scale2)
    return result


def fit_source(y,a,groups,rank,q,seed,manifold_seed,pls_dims):
    assert len(y)>=2 and len(set(groups))>=2
    anchor=y.mean(axis=0);e=y-anchor
    b=randomized_basis(e.reshape(-1,y.shape[-1]),rank,seed)
    latent=(e@b.T).reshape(len(y),-1)
    ac=a.mean(axis=0);_,_,axes=np.linalg.svd(a-ac,full_matrices=False)
    axes=axes[:len(y)-1];x=(a-ac)@axes.T
    std=np.maximum(x.std(axis=0),1e-12);h=x/std
    global_scale=max(float(np.sqrt(np.mean(np.sum(x*x,axis=1)))),1e-12)
    xr=x/global_scale
    models={}
    for dim in pls_dims:
        if dim>len(y)-1:continue
        model=PLSRegression(n_components=dim,scale=False,max_iter=1000,tol=1e-8)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            model.fit(xr,latent)
        score=model.transform(xr);score_scale=np.maximum(score.std(axis=0),1e-12)
        models[dim]=(model,score/score_scale,score_scale)
    mean,manifold=fit_response_manifold(y,q,manifold_seed)
    return dict(anchor=anchor,b=b,latent=latent,control_mean=ac,axes=axes,std=std,h=h,
        global_scale=global_scale,xr=xr,models=models,
        diagonal=diagonal_coefficients(y,a,groups,(.1,1.,10.)),
        response_mean=mean,manifold=manifold,mask=protected_response_mask(y,20))


def predict(bundle,target_control,cfg):
    u=bundle['anchor'];family=cfg['family']
    raw=(target_control-bundle['control_mean'])@bundle['axes'].T
    ht=raw/bundle['std'];latent=bundle['latent']
    if family=='source_mean':
        # Exact no-transport reference.  Return before response-manifold
        # refinement so the source-only selector uses the final comparator.
        return u.copy()
    if family=='anchor':v=u.copy()
    elif family=='legacy':
        v=u+(ht@np.linalg.lstsq(bundle['h'],latent,rcond=None)[0]).reshape(len(u),-1)@bundle['b']
    elif family=='raw_ridge':
        x=bundle['xr'];xt=raw/bundle['global_scale']
        coefficient=np.linalg.solve(x.T@x+cfg['alpha']*len(x)*np.eye(x.shape[1]),x.T@latent)
        v=u+(xt@coefficient).reshape(len(u),-1)@bundle['b']
    elif family in ('pls','pls_simplex'):
        model,hs,scale=bundle['models'][cfg['dim']]
        xt=raw/bundle['global_scale']
        if family=='pls': z=model.predict(xt[None]).ravel()
        else:
            target=model.transform(xt[None])[0]/scale
            w=simplex_weights(hs,target,cfg['tau']);z=w@latent
        v=u+z.reshape(len(u),-1)@bundle['b']
    elif family=='diagonal':
        beta,gamma=bundle['diagonal'][cfg['alpha']]
        d=(target_control-bundle['control_mean'])/(1+np.abs(bundle['control_mean']))
        v=u+d*(beta+gamma*u)
    else:raise ValueError(family)
    return selective_filter(v,project_response(v,bundle['response_mean'],bundle['manifold']),bundle['mask'],.25)


def configs(max_dim):
    out=[dict(name='legacy',family='legacy'),dict(name='source_mean',family='source_mean'),
         dict(name='anchor_filtered',family='anchor')]
    out += [dict(name=f'raw_ridge_{a}',family='raw_ridge',alpha=a) for a in (.01,.1,1.)]
    dims=[d for d in (1,2,4) if d<=max_dim]
    out += [dict(name=f'pls_{d}',family='pls',dim=d) for d in dims]
    out += [dict(name=f'pls_simplex_{d}_{t}',family='pls_simplex',dim=d,tau=t) for d in dims for t in (.1,1.)]
    out += [dict(name=f'shared_diagonal_{a}',family='diagonal',alpha=a) for a in (.1,1.,10.)]
    return out,dims


def load_input(args):
    label = args.dataset
    data = load_dataset(args.panel)
    cs, ps, y = balanced_tensor(data)
    if data.controls is None:
        raise ValueError("The response panel must contain aligned control profiles.")
    if label=='primary':
        panel_ids = {name: index for index, name in enumerate(ps)}
        common = load_common(args.common_perturbations)
        missing = sorted(set(common) - panel_ids.keys())
        if missing:
            raise ValueError(f"Missing {len(missing)} matched primary perturbations, e.g. {missing[:5]}")
        return data, cs, ps, y, {c: c for c in cs}, [panel_ids[p] for p in common]

    groups = donor_mapping(args.donor_metadata, cs)
    descriptor_names, _ = load_prior(args.descriptors)
    covered = set(descriptor_names)
    selected = [i for i, name in enumerate(ps) if name in covered]
    if not selected:
        raise ValueError("No Feng perturbations match the descriptor identifiers.")
    return data, cs, [ps[i] for i in selected], y[:, selected], groups, list(range(len(selected)))


def run(args):
    if args.output.exists():raise FileExistsError(args.output)
    data,cs,ps,full_y,group,eval_ids=load_input(args)
    selection_ids=list(eval_ids)
    output_ids=(list(range(len(ps))) if args.dataset=='primary' and args.primary_all_output
                else list(eval_ids))
    amap=dict(zip(data.control_contexts,data.controls));full_a=np.stack([amap[c] for c in cs])
    forecasts={k:[] for k in ('selected','legacy','source_copy')};truths=[];folds=[];condition={k:[] for k in forecasts}
    if args.dataset=='primary':
        legacy_cfg=json.loads(args.refinement_selection.read_text(encoding='utf-8'))
        tr_cfg=load_transport_selection(args.transport_selection)
    args.output.mkdir(parents=True)
    for outer_no,outer in enumerate(sorted(set(group.values()))):
        src=[j for j,c in enumerate(cs) if group[c]!=outer];targets=[j for j,c in enumerate(cs) if group[c]==outer]
        gene_ids=np.arange(full_y.shape[-1])
        y=full_y[:,:,gene_ids];a=full_a[:,gene_ids]
        if args.dataset=='primary':
            target=targets[0];tr=tr_cfg[cs[target]]
            rank=int(tr['gene_rank']);q=int(legacy_cfg['decisions'][target]['selected']['response_rank'])
            dep_seed=args.primary_fit_seed+10000+target;response_seed=args.primary_fit_seed+50000+target+q
        else:rank=8;q=64;dep_seed=args.seed+outer_no;response_seed=args.seed+10000+outer_no
        inner_groups=sorted({group[cs[j]] for j in src})
        min_train=min(sum(group[cs[j]]!=g for j in src) for g in inner_groups)
        menu,dims=configs(min_train-1)
        scores={c['name']:[] for c in menu}
        for inner_no,g in enumerate(inner_groups):
            train=[j for j in src if group[cs[j]]!=g];valid=[j for j in src if group[cs[j]]==g]
            bundle=fit_source(y[train],a[train],[group[cs[j]] for j in train],rank,q,
                              args.seed+100000*outer_no+1000+inner_no,
                              args.seed+100000*outer_no+2000+inner_no,dims)
            local={c['name']:[] for c in menu}
            for t in valid:
                for cfg in menu:
                    p=predict(bundle,a[t],cfg)[selection_ids]
                    m=condition_metrics(y[t,selection_ids],p,y[t,selection_ids].mean(axis=0,keepdims=True),.25)
                    local[cfg['name']].append({k:float(m[k]) for k in KEYS})
            for name,values in local.items():scores[name].append({k:float(np.mean([v[k] for v in values])) for k in KEYS})
        cv={name:{k:float(np.mean([r[k] for r in rows])) for k in KEYS} for name,rows in scores.items()}
        baseline_name=max(('legacy','source_mean'),key=lambda name:cv[name]['systema'])
        reference=cv[baseline_name]
        eligible=[cfg for cfg in menu if cv[cfg['name']]['systema']>=reference['systema']-.002
                  and cv[cfg['name']]['deg_auprc']>=reference['deg_auprc']-.005
                  and cv[cfg['name']]['rmse']<=reference['rmse']*1.01]
        selected=max(eligible,key=lambda c:(cv[c['name']]['pearson'],cv[c['name']]['systema']))
        # Do not change the outer estimator on a numerically small source-CV
        # advantage.  This threshold was frozen by the preceding 1,450-gene
        # cross-domain pilot before the formal 2,000-gene reruns.
        if cv[selected['name']]['pearson']-reference['pearson'] < args.min_switch_pearson_gain:
            selected=next(cfg for cfg in menu if cfg['name']==baseline_name)
        final=fit_source(y[src],a[src],[group[cs[j]] for j in src],rank,q,dep_seed,response_seed,dims)
        for t in targets:
            p=predict(final,a[t],selected)[output_ids]
            legacy=predict(final,a[t],dict(family='legacy'))[output_ids]
            anchor=final['anchor'][output_ids]
            truth=y[t,output_ids];truths.append(truth)
            for name,values in dict(selected=p,legacy=legacy,source_copy=anchor).items():
                forecasts[name].append(values.astype(np.float32))
                m=condition_metrics(truth,values,truth.mean(axis=0,keepdims=True),.25)
                condition[name].append({k:float(m[k]) for k in KEYS})
            np.savez_compressed(args.output/f'{cs[t]}_predictions.npz',genes=data.genes[gene_ids],perturbations=np.asarray(ps)[output_ids],
                                truth=truth.astype(np.float32),selected=p.astype(np.float32),legacy=legacy.astype(np.float32),source_copy=anchor.astype(np.float32))
        folds.append(dict(outer_group=outer,source_contexts=[cs[j] for j in src],target_contexts=[cs[j] for j in targets],
                          baseline_envelope=baseline_name,selected=selected,inner_scores=cv,
                          output_genes=len(gene_ids),departure_rank=rank,response_rank=q))
        print(args.dataset,outer,'source-selected',selected['name'],flush=True)
    macro={name:{k:float(np.mean([r[k] for r in rows])) for k in KEYS} for name,rows in condition.items()}
    sysrows={name:np.stack([condition_metrics(t,p,t.mean(axis=0,keepdims=True),.25)['systema_rows'] for t,p in zip(truths,values)]) for name,values in forecasts.items()}
    report=dict(dataset=args.dataset,seed=args.seed,primary_fit_seed=args.primary_fit_seed,
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                outer_target_responses_used_for_selection=False,
                selection='source-group nested CV; maximize Pearson with predeclared Systema/AP/RMSE noninferiority guards',
                selection_guards=dict(systema_absolute=.002,ap_absolute=.005,rmse_relative=.01),
                minimum_source_cv_pearson_gain_for_switch=args.min_switch_pearson_gain,
                fallback_rule='use the higher-Systema source-CV envelope of legacy and exact source mean',
                n_contexts=len(cs),n_perturbations=len(output_ids),
                n_selection_perturbations=len(selection_ids),primary_all_output=bool(args.primary_all_output),
                macro=macro,folds=folds,
                  paired_systema={name:perturbation_block_bootstrap(sysrows['selected']-sysrows[name],args.bootstrap,args.seed) for name in ('legacy','source_copy')})
    (args.output/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(macro,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description="Evaluate source-selected PertWeave on the primary or Feng benchmark.")
    p.add_argument('--dataset',choices=['primary','feng'],required=True)
    p.add_argument('--panel',type=Path,required=True)
    p.add_argument('--common-perturbations',type=Path,default=ROOT/'config/primary_perturbations.json')
    p.add_argument('--transport-selection',type=Path,default=ROOT/'config/primary_transport.json')
    p.add_argument('--refinement-selection',type=Path,default=ROOT/'config/primary_refinement.json')
    p.add_argument('--descriptors',type=Path,help="Matched descriptor archive required for Feng.")
    p.add_argument('--donor-metadata',type=Path,help="Author metadata CSV required for Feng.")
    p.add_argument('--bootstrap',type=int,default=10000)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=20261101)
    p.add_argument('--primary-fit-seed',type=int,default=20260924)
    p.add_argument('--min-switch-pearson-gain',type=float,default=.001)
    p.add_argument('--primary-all-output',action='store_true')
    args = p.parse_args()
    if args.dataset == 'feng' and (args.descriptors is None or args.donor_metadata is None):
        p.error("--dataset feng requires --descriptors and --donor-metadata")
    if args.bootstrap < 1:
        p.error("--bootstrap must be positive")
    run(args)
