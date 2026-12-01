"""Use other held bookings to estimate how often competing passenger-count forecasts are right."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit

from age_hazard_evidence_n29 import ART, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from infer_outcomes_from_passenger_triples_d01 import OUT as SOURCE
from inventory_support_model_disagreements_d01 import OUT as PRIOR
from reconcile_triple_counts_with_incumbent_d01 import COUNTS, STATES, TAGS, independent_table
from six_scored_releases_d01 import load

OUT=ART/'dec01_calibrate_disputed_triple_counts'
REPORT=ROOT/'reports/nov23_matched_learning_curve/calibrate_disputed_triple_counts_d01.json'


def count_adjustment(cell,anchor,observed,weight,t,q):
    # Compute observed/expected counts within each training cell, shrinking
    # missing or sparse cells toward their own forecast distribution.
    width=int(cell.max()+1)
    observed_hist=np.zeros((width,4))
    predicted_hist=np.zeros_like(observed_hist)
    np.add.at(observed_hist,(cell[t],observed[t]),weight[t])
    np.add.at(predicted_hist,cell[t],weight[t,None]*anchor[t])
    total=predicted_hist.sum(1,keepdims=True)
    # Symmetric smoothing also prevents a single surprising class from dominating sparse cells.
    prior=8*(1+predicted_hist)/(4+total)
    return ((observed_hist+prior)/(predicted_hist+prior))[cell[q]]


def run():
    ids,y,base,known,later,six,_=load()
    n=len(y)
    groups=pd.Series(ids).str[:4].astype(int).to_numpy()
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as z:
        np.testing.assert_array_equal(ids,z['ids'])
        p=expit(np.where(base,1.,-1.)*z['conf']).clip(.001,.999)
    with np.load(PRIOR/'aligned.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        quiet=six & ~a['votes'].any(1)
    wrong=y!=base[:n]
    def score(v):
        return {s:count(v[:n],m,wrong) for s,m in dict(all=known,shared=known&six[:n],quiet=known&quiet[:n]).items()}|{'test':int(v[n:].sum())}
    results={}
    masks=[]
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        with np.load(SOURCE/f'{tag}_triples.npz') as z:
            np.testing.assert_array_equal(ids,z['ids'])
            tri=z['triples']
            learned=z['counts']
        g=groups[tri[:,0]]
        orders,order_index,frequency=np.unique(g,return_inverse=True,return_counts=True)
        weight=1/frequency[order_index]
        fold=groups*4//(groups.max()+1) if tag=='contiguous' else allocation(groups,tag,4)
        outer=fold[tri[:,0]]
        inner=allocation(g,tag+'count-calibration',3)
        trainable=np.r_[known&~later,np.zeros(len(ids)-n,bool)][tri].all(1)
        actual=np.r_[y,np.zeros(len(ids)-n,bool)][tri].sum(1)
        table=independent_table(p[tri])
        anchor=np.column_stack([table[:,COUNTS==i].sum(1) for i in range(4)])
        hard=base[tri].sum(1)
        alternative=learned.argmax(1)
        disputed=hard!=alternative
        cells=[hard,hard*4+alternative]
        pools=[np.zeros(len(ids)) for _ in cells]
        people=np.bincount(tri.ravel(),minlength=len(ids))
        for k in range(4):
            for j in range(3):
                t=np.flatnonzero(trainable&(outer==k)&(inner!=j))
                q=np.flatnonzero((outer==k)&(inner==j))
                assert not np.isin(g[t],g[q]).any()
                for cell,pool in zip(cells,pools,strict=True):
                    ratio=count_adjustment(cell,anchor,actual,weight,t,q)
                    joint=table[q]*ratio[:,COUNTS]
                    pred=(joint/joint.sum(1,keepdims=True))@STATES
                    pred=np.where(disputed[q,None],pred,p[tri[q]])
                    np.add.at(pool,tri[q].ravel(),pred.ravel())
        ordinary,challenger=[(people>0)&(((v/np.maximum(people,1))>=.5)!=base) for v in pools]
        rules=dict(ordinary=ordinary,condition_on_challenger=challenger,new=challenger&~ordinary)
        masks.append(rules)
        results[tag]={key:score(mask) for key,mask in rules.items()}
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,**rules)
    results['repeated']={key:score(np.stack([r[key] for r in masks]).sum(0)>=2) for key in masks[0]}
    REPORT.write_text(json.dumps(dict(reference=59194640,results=results,method=
        'Group triples by incumbent predicted count and alternative count. Compare empirical to forecast '
        'count distributions on other whole orders inside the same first-stage holdout, giving each booking '
        'equal weight across its overlapping triples. Update the joint table on disputed counts only. Control '
        'uses the identical fitting and application samples but omits the alternative count in its cell key.'
    ),indent=2)+'\n')
    print(results)


if __name__=='__main__':
    run()
