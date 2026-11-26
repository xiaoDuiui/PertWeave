"""Hold all evaluated GPSAdb genes out of every single-cell source response.

Each target context is excluded from response fitting. The GPSAdb counts and
DESeq2 outcomes are never opened during prediction. One frozen full pipeline
constructs source responses, decomposes them, transports centred departures,
and applies its train-source response manifold. Original full-completion and
pooled MLP comparators use the identical training/test perturbation split.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from balanced_loco import balanced_tensor
from canonical_external_inputs import load_dataset
from innovation2_prior_feasibility import load_prior
from depmap_response_aligned_loco import pca_coordinates
from innovation2_double_unseen_mlp import fit_predict
from innovation2_double_unseen_matched import context_predict,select_context_alpha
from response_supervised_transport_search import fit_source,predict,configs,simplex_weights,KEYS
from feng_joint_ood_donor_prior import condition_metrics
from source_response_manifold_filter_loco import project_response,selective_filter
from apply_response_manifold_joint_ood import prediction_protection_mask

def select_source(source,controls,rank,q,seed):
    menu,dims=configs(len(source)-2);scores={c['name']:[] for c in menu}
    for t in range(len(source)):
        idx=[j for j in range(len(source)) if j!=t]
        b=fit_source(source[idx],controls[idx],idx,rank,q,seed+1000+t,seed+2000+t,dims)
        for cfg in menu:
            m=condition_metrics(source[t],predict(b,controls[t],cfg),source[t].mean(axis=0,keepdims=True),.25)
            scores[cfg['name']].append({k:float(m[k]) for k in KEYS})
    cv={name:{k:float(np.mean([r[k] for r in rr])) for k in KEYS} for name,rr in scores.items()}
    r=cv['legacy'];eligible=[c for c in menu if cv[c['name']]['systema']>=r['systema']-.002 and cv[c['name']]['deg_auprc']>=r['deg_auprc']-.005 and cv[c['name']]['rmse']<=r['rmse']*1.01]
    chosen=max(eligible,key=lambda c:(cv[c['name']]['pearson'],cv[c['name']]['systema']))
    if cv[chosen['name']]['pearson']-r['pearson']<=1e-10:chosen=menu[0]
    return chosen,cv,dims

def completed_transport(bundle,control,source_object,cfg):
    u=source_object.mean(axis=0);latent=((source_object-u)@bundle['b'].T).reshape(len(source_object),-1)
    raw=(control-bundle['control_mean'])@bundle['axes'].T;h=raw/bundle['std'];f=cfg['family']
    if f=='anchor':return u
    if f=='diagonal':
        beta,gamma=bundle['diagonal'][cfg['alpha']];d=(control-bundle['control_mean'])/(1+np.abs(bundle['control_mean']))
        return u+d*(beta+gamma*u)
    if f=='legacy':z=h@np.linalg.lstsq(bundle['h'],latent,rcond=None)[0]
    elif f=='raw_ridge':
        x=bundle['xr'];xt=raw/bundle['global_scale'];z=xt@np.linalg.solve(x.T@x+cfg['alpha']*len(x)*np.eye(x.shape[1]),x.T@latent)
    elif f in ('pls','pls_simplex'):
        model,hs,scale=bundle['models'][cfg['dim']];xt=raw/bundle['global_scale'];ht=model.transform(xt[None])[0]/scale
        if f=='pls':z=ht@np.linalg.lstsq(hs,latent,rcond=None)[0]
        else:z=simplex_weights(hs,ht,cfg['tau'])@latent
    else:raise ValueError(f)
    return u+z.reshape(len(u),-1)@bundle['b']

def run(args):
    if args.output.exists():raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    torch.set_num_threads(args.threads)
    panel=args.panel
    data=load_dataset(panel);cs,ps,y=balanced_tensor(data)
    pn,pv=load_prior(args.descriptors);lookup={p:j for j,p in enumerate(pn)}
    keep=[i for i,p in enumerate(ps) if p in lookup];ps=[ps[i] for i in keep];y=y[:,keep]
    manifest=pd.read_csv(args.manifest);requested=set(manifest.pbgene.str.upper());held=sorted(requested&set(ps))
    test=np.array([ps.index(p) for p in held]);train=np.array([i for i,p in enumerate(ps) if p not in requested])
    assert not set(np.asarray(ps)[train])&requested
    assert len(train)+len(test)==len(ps)
    covered=manifest[manifest.pbgene.str.upper().isin(held)].copy();covered.to_csv(args.output/'evaluation_manifest.csv',index=False)
    descriptors=np.stack([pv[lookup[p]] for p in ps]);x,xt=pca_coordinates(descriptors[train],descriptors[test],50,42)
    controls=dict(zip(data.control_contexts,data.controls));a=np.stack([controls[c] for c in cs]);targets=['HepG2','K562'] if args.target=='all' else [args.target]
    models={n:[] for n in ['full_method','original_full_completion','pooled_mlp','completed_source_mean']};folds=[]
    settings=SimpleNamespace(hidden_dim=256,epochs=args.epochs,batch_size=64,learning_rate=5e-5,weight_decay=1e-5)
    for target in targets:
        t=cs.index(target);src=[j for j in range(len(cs)) if j!=t];source=y[src][:,train]
        chosen,cv,dims=select_source(source,a[src],8,64,args.seed+10000*t)
        bundle=fit_source(source,a[src],src,8,64,args.seed+20000+t,args.seed+30000+t,dims)
        # Verify that inference on a response object reproduces the selected
        # measured-branch transport before completing any unseen responses.
        original=predict(bundle,a[t],chosen)
        raw_check=completed_transport(bundle,a[t],source,chosen)
        original_replay=selective_filter(raw_check,project_response(raw_check,bundle['response_mean'],bundle['manifold']),bundle['mask'],.25)
        np.testing.assert_allclose(original,original_replay,atol=1e-7,rtol=1e-6)
        seed=args.seed+1000*t;device=torch.device(args.device)
        pooled=fit_predict(np.tile(x,(len(src),1)),source.reshape(-1,y.shape[-1]),xt,settings,seed,device)
        completed=np.stack([fit_predict(x,source[j],xt,settings,seed+100*(j+1),device) for j in range(len(src))])
        alpha,alpha_cv=select_context_alpha(data,cs,y,src,train,[1e-4,.01,1.,100.])
        candidate=completed_transport(bundle,a[t],completed,chosen)
        full=selective_filter(candidate,project_response(candidate,bundle['response_mean'],bundle['manifold']),prediction_protection_mask(candidate,20),.25)
        old=context_predict(data,cs,src,t,completed,alpha)
        old_full=selective_filter(old,project_response(old,bundle['response_mean'],bundle['manifold']),prediction_protection_mask(old,20),.25)
        for n,v in dict(full_method=full,original_full_completion=old_full,pooled_mlp=pooled,completed_source_mean=completed.mean(axis=0)).items():models[n].append(v.astype(np.float32))
        folds.append(dict(target=target,sources=[cs[j] for j in src],selected=chosen,inner_scores=cv,old_context_alpha=alpha,old_alpha_cv=alpha_cv))
        np.savez_compressed(args.output/f'{target}_source_completion.npz',sources=np.asarray(cs)[src],perturbations=np.asarray(held),genes=data.genes,completed_sources=completed)
        print('completed',target,'operator',chosen['name'],flush=True)
    axes=dict(contexts=np.asarray(targets),perturbations=np.asarray(held),genes=data.genes)
    for name,values in models.items():np.savez_compressed(args.output/f'{name}.npz',**axes,predicted_effects=np.stack(values))
    protocol=dict(status='predictions_complete_GPSAdb_outcomes_not_read',task='joint perturbation-context holdout plus independent bulk-study/assay shift',
                  n_train=len(train),n_test=len(test),n_GPSAdb_database_contrasts=len(covered),held_out_genes=held,excluded_no_prior=sorted(requested-set(held)),
                  training_perturbations=np.asarray(ps)[train].tolist(),folds=folds,seed=args.seed,epochs=args.epochs,
                  source_test_responses_used_for_fit=False,target_context_responses_used_for_fit=False,GPSAdb_outcomes_used_for_selection=False,
                  response_rank=8,manifold_rank=64,protection='top20 predicted candidate magnitude',eta=.25,
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=20261106)
    p.add_argument('--panel',type=Path,required=True)
    p.add_argument('--descriptors',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True,help='Frozen GPSAdb contrast metadata, with no expression outcomes.')
    p.add_argument('--epochs',type=int,default=400);p.add_argument('--threads',type=int,default=2);p.add_argument('--device',default='cpu')
    p.add_argument('--target',choices=['all','HepG2','K562'],default='all');run(p.parse_args())
