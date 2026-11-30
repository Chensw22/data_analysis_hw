"""Swap opposite decisions only where comparable passengers are consistently ordered in reverse."""
import json
import zlib

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count
from crossfit_pairwise_manifest_evidence_n30 import OUT as FOLDS
from observable_limit_in_earth_sleepers_n30 import profiles
from rank_earth_travellers_with_identical_fields_n30 import OUT as RANK
from tabicl_pair_evidence_n30 import OUT as ARCHIVE,TAGS

REPORT=ROOT/'reports/nov23_matched_learning_curve/swap_comparable_earth_passengers_n30.json'


def swap(rows,key,g,b,z,conf,margin):
    pairs=[]
    for field in np.unique(key[rows]):
        cell=rows[key[rows]==field];pos=cell[b[cell]];neg=cell[~b[cell]]
        if not len(neg) or not len(pos):continue
        # A swap must be supported by all three cabin/peer models. The personal
        # attributes serving as matched controls have already been held fixed.
        delta=(z[neg,None,1:]-z[pos,1:]).min(2)
        if margin:delta-=conf[neg,None]+conf[pos]
        valid=(g[neg,None]!=g[pos])&(delta>0)
        utility=np.where(valid,delta,0)
        ri,ci=linear_sum_assignment(utility,maximize=True)
        for i,j in zip(ri,ci):
            if valid[i,j]:pairs.append((neg[i],pos[j]))
    return pairs


def run():
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    g=f.PassengerId.str[:4].to_numpy()
    with np.load(ARCHIVE/'reference.npz') as z:
        ids=z['ids'];y=z['y'];b=z['incumbent'];elig=z['eligible'];conf=z['conf'];known=z['all'];later=z['later']
    np.testing.assert_array_equal(f.PassengerId.to_numpy(str),ids)
    n=len(y);idx=pd.Index(ids);coarse,exact=profiles(f)
    with np.load(ART/'nov30_broad_repair_frontier/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);hard=z['scope']&~z['any']
    tests=dict(exact=(exact,False),exact_margin=(exact,True),coarse=(coarse,False),coarse_margin=(coarse,True))
    selections={}
    # A local outer fold is about twice as large as its test partition. Make two
    # similarly sized local pools so each passenger has comparable matching opportunity.
    half=np.array([zlib.crc32(group.encode())%2 for group in g])
    def evaluate(pairs):
        v=np.zeros(len(ids),bool)
        if pairs:v[np.asarray(pairs).ravel()]=True
        assert v[:n].sum()==2*(v[:n]&b[:n]).sum() and v[n:].sum()==2*(v[n:]&b[n:]).sum()
        return dict(all=count(v[:n],known,y!=b[:n]),later=count(v[:n],later,y!=b[:n]),
                    hard=count(v[:n],hard[:n],y!=b[:n]),test=int(v[n:].sum()))
    for tag in TAGS:
        with np.load(RANK/f'{tag}.npz') as z:
            np.testing.assert_array_equal(z['ids'],ids);score=z['scores'];allowed=z['pop']&elig
        plans={k:set() for k in tests}
        for k in range(8):
            with np.load(FOLDS/f'{tag}_{k}.npz') as z:
                q=idx.get_indexer(z['ids']); t=z['t']
                assert (q>=0).all() and not np.isin(g[t],g[q]).any()
            q=q[allowed[q]]
            for rows in [q[(q<n)&(half[q]==0)],q[(q<n)&(half[q]==1)],q[q>=n]]:
                for name,(key,margin) in tests.items():
                    plans[name].update(swap(rows,key,g,b,score,conf,margin))
        selections[tag]=plans
    original=list(selections.values())
    # Require the same directed pair in two fits to preserve each stratum's total.
    # Disjointness follows because each row can be matched at most once per fit.
    selections['repeat']={k:(original[0][k]&original[1][k])|(original[0][k]&original[2][k])|(original[1][k]&original[2][k]) for k in tests}
    result={tag:{k:evaluate(sorted(v)) for k,v in plans.items()} for tag,plans in selections.items()}
    result['method']='Exact or coarsened personal signatures; equal numbers of positive and negative predictions are exchanged '
    result['method']+='only when the direct context model and both matched rankers prefer the swap. Match distinct bookings '
    result['method']+='scored by the same held fold. Original query labels never enter the assignment problem.'
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
