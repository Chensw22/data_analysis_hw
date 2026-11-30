"""Count unique, repeated recoveries of the mixed-receipt misses and the cost of each combination."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import FEES, ROOT, count
from combine_order_and_receipt_exceptions_n30 import merged
from distinguish_two_receipt_exceptions_n30 import OUT as MATCH
from four_tied_releases_n30 import data
from locate_unrecovered_passengers_n30 import inventory
from shared_receipt_intensity_n30 import OUT as INTENSITY


def populations(f,y,ids,folds,conf,base,solo,same):
    n=len(y)
    paid=f[FEES].gt(0).to_numpy()
    zero=~paid.any(1)&f[FEES].notna().all(axis=1).to_numpy()
    mixed=paid[:,[1,2]].any(1)&paid[:,[0,3,4]].any(1)
    silent,covered=inventory(f,y,ids,folds,conf,base)
    scope=silent&~covered&mixed[:n]&~base['random'][:n]&same['random'][:n]&same['ordered'][:n]
    assert scope.sum()==2221 and y[scope].sum()==199
    flags=[]
    for tag,fold in folds.items():
        raw=merged(ids,fold,tag,y,zero,mixed)[:n]
        rank=np.full(n,np.nan);intensity=np.full(n,np.nan)
        for k in range(8):
            h=np.flatnonzero(fold==k)
            for where,field,model,filename,dest in [(h,2,INTENSITY,f'{tag}_{k}.npz',intensity),
                    (h[mixed[h]],2,MATCH,f'{tag}_{k}_mixed.npz',rank)]:
                with np.load(model/filename) as z:
                    p=pd.Index(z['ids']).get_indexer(ids[where])
                    assert (p>=0).all()
                    vals=z['scores'] if 'scores' in z else z['raw']
                    dest[where]=vals[p,:,field].mean(1)
        assert np.isfinite(rank[scope]).all() and np.isfinite(intensity).all()
        flags.append(np.column_stack([raw[:,0]>0,(raw[:,3]>0)&~solo[:n],raw[:,6]>0,rank>0,intensity>0]))
    repeated=flags[0]&flags[1]
    return scope,repeated


def run():
    f,y,_,ids,folds,conf,base,_,solo,same=data()
    n=len(y)
    scope,repeated=populations(f,y,ids,folds,conf,base,solo,same)
    names=['receipt_contrast','peer_receipt','transferred_single_service','matched_exception','ordinal_receipt']
    totals=repeated.sum(1)
    res={k:{'all':count(repeated[:,j],scope,y),
            'exclusive':count(repeated[:,j]&(totals==1),scope,y)} for j,k in enumerate(names)}
    union={str(k):count(totals>=k,scope,y) for k in range(1,len(names)+1)}
    pairs={a+'+'+b:count(repeated[:,i]&repeated[:,j],scope,y)
           for (i,a),(j,b) in combinations(enumerate(names),2)}
    fees=f[FEES].fillna(0).to_numpy()[:n]
    money_retail=fees[:,[1,2]].sum(1); money_personal=fees[:,[0,3,4]].sum(1)
    strata={}
    for name,group in dict(larger_retail=money_retail>money_personal,larger_or_equal_personal=money_personal>=money_retail,
                           solo=solo[:n],multi=~solo[:n]).items():
        zone=scope&group
        strata[name]=dict(errors=int((zone&y).sum()),otherwise_correct=int((zone&~y).sum()),
                          any_family=count(totals>0,zone,y),two_families=count(totals>=2,zone,y))
    report=dict(population=2221,errors=199,otherwise_correct=2022,methods=res,at_least=union,pairs=pairs,groups=strata,
                uncovered_errors=int((scope&y&(totals==0)).sum()),method='Local four-release agreement on mixed purchases '
                'with an original non-transport prediction and no repeat recovery by four previously audited sources after '
                'six historical families stayed silent. Direct votes from five later methods count only when the same '
                'method requests transport in both outer allocations. These rules are descriptive on this 2,221-row '
                'population and use no leaderboard-derived individual outcomes.')
    print(report,flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/audit_remaining_mixed_receipt_votes_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
