"""Evaluate the same passenger in a fixed TabICL context under symmetric billing perturbations."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from compare_local_manifest_contexts_d01 import OUT as CONTEXT, TAGS

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/dec01_integrate_receipt_perturbations_tabicl'
REPORT=ROOT/'reports/nov23_matched_learning_curve/integrate_receipt_perturbations_tabicl_d01.json'
FEES=['RoomService','FoodCourt','ShoppingMall','Spa','VRDeck']


def perturb(frame,step,fixed_total):
    result=frame.copy()
    amount=result[FEES].to_numpy(float)
    direction=np.array([-1,1,1,-1,-1]) if fixed_total else np.ones(5)
    moved=amount*np.exp(step*direction)
    if fixed_total:
        summed=np.nansum(moved,axis=1)
        moved*=np.divide(np.nansum(amount,axis=1),summed,out=np.ones(len(summed)),where=summed>0)[:,None]
        np.testing.assert_allclose(np.nansum(moved,axis=1),np.nansum(amount,axis=1))
    np.testing.assert_array_equal(np.isnan(moved),np.isnan(amount))
    np.testing.assert_array_equal(moved>0,amount>0)
    result[FEES]=moved
    return result


def worker():
    import torch
    from tabicl_routed_context_n23 import DIGEST,WEIGHT,TabICLClassifier
    assert hashlib.sha256(WEIGHT.read_bytes()).hexdigest()==DIGEST
    torch.set_num_threads(2)
    raw=pd.read_pickle(CONTEXT/'features.pkl')
    with np.load(CONTEXT/'design.npz') as a:
        ids,y,groups=a['ids'],a['y'],a['groups']
    for tag in TAGS:
        scores=np.full((len(ids),5),np.nan)
        for path in sorted(CONTEXT.glob(f'{tag}_*_*.npz')):
            with np.load(path) as a:
                q,s=a['q'],a['train1']
                np.testing.assert_array_equal(ids[q],a['ids'])
                np.testing.assert_array_equal(y[s],a['y1'])
                assert not np.isin(groups[q],groups[s]).any() and np.isnan(scores[q]).all()
                original=a['p'][:,1]
            model=TabICLClassifier(n_estimators=1,model_path=WEIGHT,allow_auto_download=False,device='cpu',
                      batch_size=1,n_jobs=2,random_state=3911,kv_cache=False,use_amp=False,use_fa3=False)
            model.fit(raw.iloc[s],y[s])
            query=raw.iloc[q]
            exact=model.predict_proba(query)[:,1]
            np.testing.assert_allclose(exact,original,atol=.00002)
            scores[q,0]=exact
            for i,(step,fixed) in enumerate([(-.2,False),(.2,False),(-.2,True),(.2,True)],1):
                scores[q,i]=model.predict_proba(perturb(query,step,fixed))[:,1]
        assert np.isfinite(scores).all()
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=scores)
        print(tag,flush=True)


def run():
    from age_hazard_evidence_n29 import count
    from inventory_support_model_disagreements_d01 import OUT as PREVIOUS
    from six_scored_releases_d01 import load
    OUT.mkdir(exist_ok=True)
    subprocess.run([str(ROOT/'.venv-tabpfn/bin/python'),__file__,'worker'],check=True)
    ids,y,b,known,later,six,_=load()
    n=len(y)
    wrong=y!=b[:n]
    f=pd.read_pickle(CONTEXT/'features.pkl')
    paid=f[FEES].gt(0).any(axis=1).to_numpy()
    mixed=f[FEES[1:3]].gt(0).any(axis=1).to_numpy()&f[[FEES[0],*FEES[3:]]].gt(0).any(axis=1).to_numpy()
    with np.load(PREVIOUS/'aligned.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        quiet=six&~a['votes'].any(1)
    def stats(v):
        areas=dict(all=known,shared=known&six[:n],quiet=known&quiet[:n],late=known&later)
        return {key:count(v[:n],m,wrong) for key,m in areas.items()}|{'test':int(v[n:].sum())}
    masks=[]
    results={}
    for tag in TAGS:
        with np.load(OUT/f'{tag}.npz') as a:
            np.testing.assert_array_equal(a['ids'],ids)
            p=a['scores']
        scores=np.c_[p[:,0],p[:,:3].mean(1),p[:,[0,3,4]].mean(1),p.mean(1)]
        ordinary,scale,basket,both=((scores>=.5)!=b[:,None]).T
        rules=dict(scale=paid&scale&~ordinary,basket=mixed&basket&~ordinary,combined=paid&both&~ordinary,
                   both_views=mixed&basket&scale&~ordinary,stable_under_all=paid&((p>=.5)!=b[:,None]).all(1))
        masks.append(rules)
        results[tag]=dict(correct=((scores[:n][known]>=.5)==y[known,None]).sum(0).tolist(),
                          actions={key:stats(v) for key,v in rules.items()})
    results['repeated']={key:stats(np.stack([r[key] for r in masks]).sum(0)>=2) for key in masks[0]}
    REPORT.write_text(json.dumps(dict(reference=59194640,results=results,method=
        'Reuse the validated 768-person local context for every held passenger. Verify the original model '
        'score against the archive, then integrate over the original receipt and symmetric log changes '
        'to total spending or to relative retail/service intensity at fixed total. Missing and zero entries '
        'stay fixed. The compared models share the same training orders, features, weights and seed.'
    ),indent=2)+'\n')
    print(results['repeated'])


if __name__=='__main__':
    if sys.argv[1:]==['worker']:
        worker()
    else:
        run()
