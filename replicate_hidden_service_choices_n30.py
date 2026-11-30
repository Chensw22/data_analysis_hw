"""Check a fixed hidden-item objection in two further complete booking allocations."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count
from audit_remaining_mixed_receipt_votes_n30 import populations
from four_tied_releases_n30 import data
from route_consensus_age_receipt_n30 import membership
from service_subset_substitution_n30 import OUT as PREVIOUS,design,fit

OUT=ART/'nov30_replicate_hidden_service_choices'
SEEDS=(39461,39467)


def votes(raw):
    return (raw[:,0]>0)&(raw[:,1:].max(axis=1)<=0)


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same=data()
    n=len(y);idx=pd.Index(ids);groups=f.PassengerId.str[:4].to_numpy()
    context,x,key,allowed,mixed=design(f)
    scope,prior=populations(f,y,ids,folds,conf,base,solo,same)
    targets=scope&~prior.any(1)
    eligible=mixed&same['random']&same['ordered']&~base['random']&~base['ordered']
    OUT.mkdir(exist_ok=True)
    ballots=[];report={}
    def counts(flag):
        return dict(all=count(flag[:n],masks['random']['all'],y),fresh=count(flag[:n],masks['random']['new_orders'],y),
                    scope199=count(flag[:n],scope,y),remaining178=count(flag[:n],targets,y),test=int(flag[n:].sum()))
    for tag in [*folds,*map(str,SEEDS)]:
        use=np.full(len(ids),False)
        if tag in folds:
            fold=folds[tag]
        else:
            seed=int(tag);fold=np.full(n,-1,int)
            for k,(_,h) in enumerate(GroupKFold(8,shuffle=True,random_state=seed).split(g,groups=g)):
                fold[h]=k
            total=np.r_[fold,membership(groups[n:],tag,g,fold)]
        for k in range(8):
            t=np.flatnonzero((fold!=k)&mixed[:n])
            if tag in folds:
                path=PREVIOUS/f'{tag}_{k}.npz'
            else:
                q=np.flatnonzero((total==k)&mixed)
                path=OUT/f'{tag}_{k}.npz'
                if not path.exists():
                    vals=fit(context,x,key,allowed,y,groups,t,q)
                    np.savez_compressed(path,t=t,y=y[t],ids=ids[q],scores=vals)
            with np.load(path) as z:
                np.testing.assert_array_equal(z['t'],t)
                np.testing.assert_array_equal(z['y'],y[t])
                positions=idx.get_indexer(z['ids'])
                assert (positions>=0).all() and not np.isin(groups[t],groups[positions]).any()
                np.testing.assert_array_equal(positions[positions<n],np.flatnonzero((fold==k)&mixed[:n]))
                if tag not in folds:np.testing.assert_array_equal(positions,q)
                use[positions]=votes(z['scores'])
        flag=eligible&use
        ballots.append(flag)
        report[tag]=counts(flag)
        print(tag,report[tag],flush=True)
    original=ballots[0]&ballots[1];extra=ballots[2]&ballots[3]
    final=original&(ballots[2]|ballots[3])
    for name,flag in [('original',original),('extra_pair',extra),('original_plus_at_least_one',final),('all_four',original&extra)]:
        report[name]=counts(flag)
    assert report['original']['all']=={'fixed':5,'harmed':2} and report['original']['test']==4
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,votes=np.stack(ballots),eligible=eligible,primary=final)
    report['method']='Fix the original two-fit rule: the sorted-amount prior predicts transport and all three models restoring actual service identities predict no transport, among mixed purchasers for whom all scored parents predict no transport. Refit two further random group allocations. Require both original fits and at least one new fit to support the final candidate. Additional allocations reuse labeled passengers. Use no test labels or public scores.'
    print(report,flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/replicate_hidden_service_choices_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
