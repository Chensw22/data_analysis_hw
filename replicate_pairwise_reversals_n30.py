"""Recheck passenger-field interactions with two more held-booking allocations."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from crossfit_pairwise_manifest_evidence_n30 import OUT as ORIGINAL, fields, fit
from four_tied_releases_n30 import data
from locate_unrecovered_passengers_n30 import inventory
from paired_view_interactions_n28 import matrices
from route_consensus_age_receipt_n30 import membership

OUT = ART / 'nov30_replicate_pairwise_reversals'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/replicate_pairwise_reversals_n30.json'


def run():
    f,y,_,ids,folds,conf,base,masks,_,same=data()
    n=len(y)
    idx=pd.Index(ids)
    g=f.PassengerId.str[:4].to_numpy()
    b=base['random']
    eligible=same['random'] & same['ordered'] & (b==base['ordered'])
    silent,covered=inventory(f,y,ids,folds,conf,base)
    scope=silent & ~covered & eligible[:n]
    x=fields(f)
    sizes=x.max(0)+1
    raw=np.column_stack(matrices(f))
    tags=dict(folds)
    for seed in (30617,31817,35729):
        cut=np.empty(n,int)
        for k,(_,h) in enumerate(GroupKFold(8,shuffle=True,random_state=seed).split(x[:n],groups=g[:n])):
            cut[h]=k
        tags[str(seed)]=cut
    OUT.mkdir(exist_ok=True)
    votes=[]
    details={}
    def stats(flag):
        wr=y!=b[:n]
        return dict(all=count(flag[:n],masks['random']['all'],wr),within=count(flag[:n],scope,wr),
                    later_within=count(flag[:n],scope&masks['random']['new_orders'],wr),
                    positive_parent=count(flag[:n],scope&b[:n],wr),negative_parent=count(flag[:n],scope&~b[:n],wr))
    for j,(tag,fold) in enumerate(tags.items()):
        rawscore=np.full((len(ids),3),np.nan)
        tf=membership(g[n:],tag,g[:n],fold)
        folder=ORIGINAL if j<3 else OUT
        for k in range(8):
            path=folder/f'{tag}_{k}.npz'
            t=np.flatnonzero(fold!=k)
            q=np.r_[np.flatnonzero(fold==k), n+np.flatnonzero(tf==k)]
            if j>=3 and not path.exists():
                s=fit(x,sizes,raw,y,g,t,q)
                np.savez_compressed(path,ids=ids[q],t=t,labels=y[t],scores=s)
            with np.load(path) as z:
                np.testing.assert_array_equal(z['ids'],ids[q])
                np.testing.assert_array_equal(z['t'],t)
                np.testing.assert_array_equal(z['labels'],y[t])
                assert (idx.get_indexer(z['ids'])==q).all()
                rawscore[q]=z['scores']
        assert np.isfinite(rawscore).all()
        direct,pairs,aug=(rawscore*np.where(b,-1,1)[:,None]).T
        vote=eligible & (direct<=0) & (pairs>0) & (aug>0)
        votes.append(vote)
        details[tag]=stats(vote)
    bank=np.stack(votes)
    primary=bank[:3].sum(0)>=2
    checks=bank[3:].sum(0)
    for name,flag in dict(primary=primary,extra_either=checks>0,both_extra=checks==2,
                          confirmed=primary&(checks>0),both_confirm=primary&(checks==2)).items():
        details[name]=stats(flag)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,votes=bank,eligible=eligible)
    report=dict(results=details,method='First three fits define the candidate interaction reversal. Two new whole-order '
                'allocations refit both levels; compare either and both confirmations. Same passenger outcomes are reused.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print({k:v['within'] for k,v in details.items()},flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
