"""Replicate the orthogonal zero-receipt correction on two independently resampled booking fits."""
import json

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count
from orthogonal_receipt_contrast_n30 import outcome_contrast
from paired_view_interactions_n28 import matrices
from route_consensus_age_receipt_n30 import membership
from refit_zero_receipt_dissent_panel_n30 import OUT as PANEL
from three_tied_releases_n30 import data

OUT=ART/'nov30_orthogonal_zero_replicates'
SEEDS=(38693,38737)


def run():
    f,y,groups,ids,_,_,base,masks,_,_=data()
    n=len(y);g=f.PassengerId.str[:4].to_numpy()
    fees=f[FEES]
    positive=fees.gt(0).to_numpy()
    zero=~positive.any(1)&fees.notna().all(axis=1).to_numpy()
    mixed=positive[:,[0,3,4]].any(1)&positive[:,[1,2]].any(1)
    domain=zero|mixed
    r,b,s,p=matrices(f)
    x=np.c_[r,s,p];full=np.c_[x,b]
    OUT.mkdir(exist_ok=True)
    votes=[]
    for seed in SEEDS:
        fold=np.empty(n,int)
        for k,(_,h) in enumerate(GroupKFold(8,shuffle=True,random_state=seed).split(groups,groups=groups)):
            fold[h]=k
        allfolds=np.r_[fold,membership(g[n:],str(seed),groups,fold)]
        proposal=np.zeros(len(ids),bool)
        for k in range(8):
            train=np.flatnonzero((fold!=k)&domain[:n])
            # The evaluated model uses both domains at prediction. Include mixed queries to
            # preserve that interface and subsequently evaluate complete zero bills only.
            q=np.flatnonzero((allfolds==k)&domain)
            dst=OUT/f'{seed}_{k}.npz'
            if not dst.exists():
                scores=outcome_contrast(x,full,mixed,y,train,q,g)
                np.savez_compressed(dst,ids=ids[q],t=train,y=y[train],scores=scores)
            with np.load(dst) as z:
                for key,v in [('ids',ids[q]),('t',train),('y',y[train])]:np.testing.assert_array_equal(z[key],v)
                proposal[q]=z['scores'][:,2]<0
        votes.append(proposal&zero)
        print(seed,int(proposal[:n].sum()),flush=True)
    with np.load(PANEL/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        eligible=zero&base['random']&(base['random']==base['ordered'])&z['historic_random']&z['historic_ordered']
        eligible&=~(z['random_old']|z['ordered_old']).any(1)&~(z['random_new']&z['ordered_new']).any(1)
        start=z['random_orthogonal']&z['ordered_orthogonal']&eligible
    assert count(start[:n],masks['random']['all'],base['random'][:n]!=y)=={'fixed':4,'harmed':0}
    unique=base['random'][:n]!=y
    final=start&(votes[0]|votes[1])
    report={}
    for key,change in dict(original=start,first=votes[0]&eligible,second=votes[1]&eligible,
                           original_plus_one=final,all_four=start&votes[0]&votes[1]).items():
        report[key]=dict(all=count(change[:n],masks['random']['all'],unique),
                         fresh=count(change[:n],masks['random']['new_orders'],unique),test=int(change[n:].sum()))
    np.savez_compressed(OUT/'aligned.npz',ids=ids,eligible=eligible,original=start,votes=np.stack(votes),primary=final)
    with np.load(OUT/'aligned.npz') as z:
        np.testing.assert_array_equal(z['original']&z['votes'].any(0),final)
    report['method']='Freeze the previously identified 242-error region from the first two protocols. Fit the orthogonal conditional difference afresh with two random booking allocations. The candidate requires both original fits and at least one additional fit. Each test booking receives a training-size-matched fit; the fixed historic champion test predictions remain the same. Evaluation reuses the historical labels and region selection.'
    print(report,flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/replicate_orthogonal_zero_exceptions_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
