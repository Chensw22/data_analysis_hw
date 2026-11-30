"""Test whether the observed destination independently supports a correction after conditioning on spending."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from audit_shared_failure_directions_n29 import test_consensus
from corroborated_foundation_review_n30 import layout,route_lr
from joint_split_search_n30 import OUT as SEARCH
from locate_unrecovered_passengers_n30 import inventory
from paired_view_interactions_n28 import matrices
from route_consensus_age_receipt_n30 import membership
from three_tied_releases_n30 import data

OUT=ART/'nov30_receipt_conditioned_destination'
REPORT=ROOT/'reports/nov23_matched_learning_curve/receipt_conditioned_destination_n30.json'
SEED=39301


def proposals(raw,b,conf,eligible):
    prior,sham1,paid,sham2=(raw*np.where(b,-1.,1.)[:,None]).T
    return dict(original=eligible&(prior>conf),conditioned=eligible&(paid>conf),
                both=eligible&(np.minimum(prior,paid)>conf),
                stronger_than_sham=eligible&(np.minimum(prior,paid)>conf)&(prior>sham1)&(paid>sham2),
                new_over_registration=eligible&(paid>conf)&(prior<=conf)&(paid>sham2))


def run():
    f,y,_,ids,folds,conf,base,masks,solo,same=data()
    n=len(y);g=f.PassengerId.str[:4].to_numpy();index=pd.Index(ids)
    x,d,strata=layout(f)
    _,bills,_,party=matrices(f)
    # The matrices' party block uses companion sleep, age and spending only.
    # Destination (the response) is absent from both designs.
    rich=np.c_[x,bills,party]
    paid=f[FEES].gt(0).to_numpy()
    mixed=paid[:,[1,2]].any(1)&paid[:,[0,3,4]].any(1)
    zero=(f[FEES].eq(0)).all(axis=1).to_numpy()
    bill_type=(paid[:,[1,2]].any(1)).astype(int)+2*paid[:,[0,3,4]].any(1)
    strata2=4*strata+bill_type
    silent,covered=inventory(f,y,ids,folds,conf,base)
    still=silent&~covered
    hist=np.r_[masks['random']['hard']&masks['ordered']['hard'],test_consensus(f,y,ids)]
    b=base['random']
    eligible=hist&same['random']&same['ordered']&(b==base['ordered'])&(d>=0)
    fold3=np.zeros(n,int)
    for k,(_,h) in enumerate(GroupKFold(8,shuffle=True,random_state=SEED).split(g[:n],groups=g[:n])):fold3[h]=k
    OUT.mkdir(exist_ok=True)
    plans={}
    for tag,fold in dict(**folds,replicate=fold3).items():
        raw=np.full((len(f),4),np.nan)
        for k in range(8):
            t=np.flatnonzero(fold!=k)
            if tag in folds:
                with np.load(SEARCH/f'{tag}_{k}.npz') as z:q=index.get_indexer(z['ids'])
            else:
                code=membership(g[n:],str(SEED),g[:n],fold)
                q=np.r_[np.flatnonzero(fold==k),n+np.flatnonzero(code==k)]
            np.testing.assert_array_equal(q[q<n],np.flatnonzero(fold==k))
            assert (q>=0).all() and not np.isin(g[t],g[q]).any()
            path=OUT/f'{tag}_{k}.npz'
            if not path.exists():
                a=route_lr(x,d,strata,y,t,q)
                c=route_lr(rich,d,strata2,y,t,q)
                np.savez_compressed(path,t=t,labels=y[t],ids=ids[q],scores=np.c_[a,c])
            with np.load(path) as z:
                for key,v in [('t',t),('ids',ids[q]),('labels',y[t])]:np.testing.assert_array_equal(z[key],v)
                raw[q]=z['scores']
        assert np.isfinite(raw).all()
        plans[tag]=proposals(raw,b,conf,eligible)
    triple=[*plans.values()]
    plans['majority']={k:np.stack([v[k] for v in triple]).sum(0)>=2 for k in triple[0]}
    report={}
    for tag,flags in plans.items():
        rows={}
        for name,mask in flags.items():
            zone={}
            for family,where in dict(all=np.ones(len(ids),bool),zero_false_alarm=zero&b,mixed_miss=mixed&~b).items():
                edit=mask&where
                zone[family]=dict(paired=count(edit[:n],masks['random']['all'],y!=b[:n]),
                                  remaining=count(edit[:n],still,y!=b[:n]),fresh=count(edit[:n],masks['random']['new_orders'],y!=b[:n]),
                                  test=int(edit[n:].sum()))
            rows[name]=zone
        report[tag]=rows
        print(tag,[(k,v['all']['paired'],v['all']['remaining'],v['all']['test']) for k,v in rows.items()],flush=True)
    report['method']=('Score each actual itinerary under both possible transport outcomes using registration alone, then '
                      'also condition on the observed bill and companion spending. Test the likelihood ratio against the '
                      'historical reference margin among consensus passengers with a recorded destination. Shuffle destination '
                      'within comparable contextual strata for a negative control. Locally the reference and eligibility are '
                      'fixed across three outer allocations. All test records receive matched-size held-booking fits.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
