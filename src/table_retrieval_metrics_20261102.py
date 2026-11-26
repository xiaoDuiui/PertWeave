"""Matched source-RMS Top-50 and target-effect AP100 from frozen predictions."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def row_corr(a,b):
    a=a-a.mean(axis=-1,keepdims=True);b=b-b.mean(axis=-1,keepdims=True)
    denom=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    return np.divide((a*b).sum(axis=-1),denom,out=np.zeros_like(denom),where=denom>1e-12)

def average_precision_rows(labels,scores):
    """Threshold-grouped average precision, including exact ties."""
    order=np.argsort(-scores,axis=1,kind='stable');s=np.take_along_axis(scores,order,axis=1)
    y=np.take_along_axis(labels,order,axis=1);tp=np.cumsum(y,axis=1)
    end=np.ones_like(y,dtype=bool);end[:,:-1]=s[:,:-1]!=s[:,1:]
    last=np.maximum.accumulate(np.where(end,tp,0),axis=1)
    previous=np.zeros_like(tp);previous[:,1:]=last[:,:-1]
    contributions=np.where(end,(tp-previous)*tp/np.arange(1,y.shape[1]+1),0)
    return contributions.sum(axis=1)/labels.sum(axis=1)

def evaluate(truth,prediction,source_indices,context_weights):
    assert truth.shape==prediction.shape and np.isfinite(prediction).all()
    top=np.take_along_axis(truth,source_indices,axis=2);hat=np.take_along_axis(prediction,source_indices,axis=2)
    p=row_corr(top,hat);ap=[]
    for ci in range(len(truth)):
        labels=np.zeros_like(truth[ci],dtype=bool)
        idx=np.argsort(-np.abs(truth[ci]),axis=1,kind='stable')[:,:100]
        np.put_along_axis(labels,idx,True,axis=1)
        ap.append(average_precision_rows(labels,np.abs(prediction[ci])))
    by=[dict(source_top50_pearson=float(p[i].mean()),ap100=float(ap[i].mean())) for i in range(len(truth))]
    return dict(macro={k:float(sum(w*r[k] for w,r in zip(context_weights,by))) for k in by[0]},by_context=by)

def canonical_reference(path):
    with np.load(path) as f:return {k:f[k] for k in f.files}

def prediction_from_file(path,reference,target=None):
    with np.load(path) as f:
        keys=f.files;predkey=next((k for k in ['prediction','predicted_effects','predicted','morph','pred'] if k in keys),None)
        if predkey is None:raise ValueError(f'Unknown prediction key: {path}: {keys}')
        value=f[predkey].astype(float)
        perts=f['perturbations'].astype(str);genes=f['genes'].astype(str)
        pi=[perts.tolist().index(str(p)) for p in reference['perturbations']];gi=[genes.tolist().index(str(g)) for g in reference['genes']]
        if value.ndim==2:
            assert target is not None
            value=value[np.ix_(pi,gi)]
            if 'truth' in keys:np.testing.assert_allclose(f['truth'][np.ix_(pi,gi)],reference['truth'][target],atol=2e-7,rtol=0)
            return value
        assert value.ndim==3
        names=f['contexts'].astype(str).tolist();lookup={c.lower():i for i,c in enumerate(names)}
        if target is not None:
            ci=lookup[str(reference['contexts'][target]).lower()]
            value=value[ci][np.ix_(pi,gi)]
            if 'truth' in keys:np.testing.assert_allclose(f['truth'][ci][np.ix_(pi,gi)],reference['truth'][target],atol=2e-7,rtol=0)
            return value
        ci=[lookup[str(c).lower()] for c in reference['contexts']]
        value=value[np.ix_(ci,pi,gi)]
        if 'truth' in keys:np.testing.assert_allclose(f['truth'][np.ix_(ci,pi,gi)],reference['truth'],atol=2e-7,rtol=0)
        return value

def remote_main(a):
    ref=canonical_reference(a.reference);root=a.outputs_root
    config={
      'CPA':[[root/'cpa_level2_inference/seed42/combined_predictions.npz']],
      'GEARS':[[root/f'gears_level2_seed{s}_predictions.npz'] for s in [42,43,44]],
      'scGPT':[[root/'scgpt_level2_seed42_predictions.npz']],
      'scFoundation':[[root/f'scfoundation_level2_formal_seed{s}.npz'] for s in [42,43,44]],
      'STATE':[[root/f'state_level2_inference/seed{s}/state_seed{s}_matched.npz'] for s in [42,43,44]],
      'MORPH':[[root/f'morph_level2_{c}_seed{s}.npz' for c in ref['contexts']] for s in [42,43,44]],
      'PertAdapt':[[root/f'supplemental_20261020/pertadapt_protocol_matched_seed{s}.npz'] for s in [42,43,44]],
    }
    existing=json.loads(a.output.read_text()) if a.output.exists() else {}
    results=existing.get('results',{});errors=existing.get('errors',{})
    for method,runs in config.items():
        if method in results and 'run_mean' in results[method]:continue
        try:
            predictions=[];files=[]
            for paths in runs:
                value=prediction_from_file(paths[0],ref) if len(paths)==1 else np.stack([prediction_from_file(path,ref,i) for i,path in enumerate(paths)])
                predictions.append(value)
                files.extend(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths)
            result=evaluate(ref['truth'],np.mean(predictions,axis=0),ref['source_top50_indices'],ref['context_weights'])
            per_run=[evaluate(ref['truth'],v,ref['source_top50_indices'],ref['context_weights'])['macro'] for v in predictions]
            result['run_mean']={k:float(np.mean([v[k] for v in per_run])) for k in per_run[0]}
            result['run_sd']={k:float(np.std([v[k] for v in per_run],ddof=1)) if len(per_run)>1 else None for k in per_run[0]}
            result['per_run']=per_run
            result.update(n_fits=len(runs),aggregation='frozen prediction ensemble, then context metrics',files=files)
            results[method]=result;errors.pop(method,None);print(method,result['macro'],flush=True)
        except Exception as e:
            errors[method]=str(e);print('NEEDS_AUDIT',method,str(e),flush=True)
        a.output.write_text(json.dumps(dict(results=results,errors=errors),indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--reference',type=Path,required=True);parser.add_argument('--outputs-root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    remote_main(parser.parse_args())
