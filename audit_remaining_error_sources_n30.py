"""Count which of 483 prior failures are reachable with new information about bills, booking or position."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count
from tabicl_pair_evidence_n30 import OUT as ARCHIVE,TAGS

OUT=ART/'nov30_remaining_error_sources'
REPORT=ROOT/'reports/nov23_matched_learning_curve/audit_remaining_error_sources_n30.json'


def run():
    with np.load(ARCHIVE/'reference.npz') as z:
        ids=z['ids'];y=z['y'];b=z['incumbent'];eligible=z['eligible']
    n=len(y);wrong=y!=b[:n];sgn=np.where(b,-1.,1.)
    def read(folder,filename='aligned.npz'):
        z=np.load(ART/('nov30_'+folder)/filename)
        np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
        return z
    with read('broad_repair_frontier') as z:
        old=z['scope']&~z['any']
    assert int((old[:n]&wrong).sum())==483
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(f.PassengerId.to_numpy(str),ids)
    paid=f[FEES].gt(0).to_numpy();zero=~paid.any(1)
    mixed=paid[:,[1,2]].any(1)&paid[:,[0,3,4]].any(1)
    areas=dict(zero_positive=zero&b,mixed_negative=mixed&~b,other=~((zero&b)|(mixed&~b)))
    sources={}
    with read('reconcile_age_sleep_receipt_conditionals') as z:
        sources['age_sleep_receipt']=(np.stack([z[t][:,3]*sgn>0 for t in TAGS]).sum(0)>=2)&eligible
    with read('learned_party_budget_balance') as z:sources['party_budget']=z['2_full']
    with read('convolve_exclusive_family_prices') as z:sources['service_prices']=z['2_full']
    with read('replicate_spatial_partition_evidence') as z:sources['location']=z['votes'][:3,0].sum(0)>=2
    for name,folder,column in [('adjusted_side','orthogonal_ship_side',3),('same_fields','rank_earth_travellers_with_identical_fields',3),
                               ('route_surface','earth_zero_route_side_surfaces',2)]:
        flags=[]
        for t in TAGS:
            with read(folder,t+'.npz') as z:
                mask=z['known'] if name=='adjusted_side' else z['pop']
                flags.append((z['scores'][:,column]*sgn>0)&mask)
        sources[name]=(np.stack(flags).sum(0)>=2)&eligible
    def stats(flag):
        flag=flag&old
        return dict(total=count(flag[:n],old[:n],wrong),test=int(flag[n:].sum()),
                    **{k:count(flag[:n],v[:n],wrong) for k,v in areas.items()})
    names=list(sources);votes=np.stack(list(sources.values()));support=votes.sum(0)
    rows={k:dict(direct=stats(v),exclusive=stats(v&(support==1))) for k,v in sources.items()}
    coverage={str(i):stats(support>=i) for i in range(1,len(votes)+1)}
    pairs={a+'+'+c:stats(sources[a]&sources[c]) for a,c in combinations(names,2)}
    strict=old&(support==0)
    def remaining(region):
        mask=region&strict
        return dict(errors=int((wrong&mask[:n]).sum()),correct=int((~wrong&mask[:n]).sum()),test=int(mask[n:].sum()))
    unresolved={k:remaining(v) for k,v in dict(all=np.ones(len(ids),bool),**areas).items()}
    assert unresolved['all']['errors']+coverage['1']['total']['fixed']==483
    report=dict(sources=rows,at_least=coverage,pairs=pairs,still_unrecovered=unresolved,
                method='The same passenger must be challenged in two of three booking partitions by an individual '
                       'mechanism before its vote counts. Intersections and unions are computed at passenger level '
                       'in the previously untouched 483-error population with all originally correct controls. '
                       'The unchallenged population is a descriptive inventory, not an estimate of irreducible noise.')
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,old=old,still_unrecovered=strict,votes=votes,names=np.array(names))
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print({k:v['total'] for k,v in coverage.items()},report['still_unrecovered'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
