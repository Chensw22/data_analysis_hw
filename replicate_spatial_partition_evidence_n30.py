"""Test the preselected spatial-risk vote on two additional, independently routed order partitions."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count
from paired_view_interactions_n28 import matrices
from posterior_cabin_segments_n30 import OUT as ORIGINAL,fit,geometry
from route_consensus_age_receipt_n30 import membership
from tabicl_pair_evidence_n30 import OUT as ARCHIVE,TAGS

OUT=ART/'nov30_replicate_spatial_partition_evidence'
REPORT=ROOT/'reports/nov23_matched_learning_curve/replicate_spatial_partition_evidence_n30.json'


def run():
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    with np.load(ARCHIVE/'reference.npz') as z:
        ids=z['ids'];y=z['y'];b=z['incumbent'];elig=z['eligible'];known=z['all'];later=z['later']
    np.testing.assert_array_equal(f.PassengerId.to_numpy(str),ids)
    n=len(y);g=f.PassengerId.str[:4].to_numpy()
    with np.load(ART/'nov30_broad_repair_frontier/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);scope=z['scope'];hard=scope&~z['any']
    lane,address,sham=geometry(f)
    reg,bills,berth,party=matrices(f);x=np.c_[reg,bills,party,pd.get_dummies(lane,dtype=float)];full=np.c_[x,berth]
    a=f[FEES].gt(0).to_numpy();kind=a[:,[1,2]].any(1).astype(int)+2*a[:,[0,3,4]].any(1)
    OUT.mkdir(exist_ok=True);votes=[]
    for tag in (*TAGS,'39019','43037'):
        path=(ORIGINAL if tag in TAGS else OUT)/f'{tag}.npz'
        if not path.exists():
            seed=int(tag);fold=np.full(n,-1)
            for k,(_,h) in enumerate(GroupKFold(8,shuffle=True,random_state=seed).split(g[:n],groups=g[:n])):fold[h]=k
            tf=membership(g[n:],tag,g[:n],fold)
            scores=np.full((2,len(ids),6),np.nan)
            for k in range(8):
                t=np.flatnonzero(fold!=k);q=np.r_[np.flatnonzero(fold==k),n+np.flatnonzero(tf==k)]
                scores[:,q]=fit(x,full,lane,address,sham,kind,g,y,t,q)
            assert np.isfinite(scores).all()
            np.savez_compressed(path,ids=ids,y=y,scores=scores,fold=fold)
        with np.load(path) as z:
            np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
            raw,_,fake,real,_,local=(z['scores'].mean(0)*np.where(b,-1.,1.)[:,None]).T
        area=elig&(lane!='?')
        votes.append(np.stack([area&(real>0),area&(local>0),area&(real>0)&(fake<=0)&(raw<=0)]))
    bank=np.stack(votes)
    def measure(v):
        wr=y!=b[:n]
        return dict(all=count(v[:n],known,wr),later=count(v[:n],later,wr),historical=count(v[:n],scope[:n],wr),
                    hardest=count(v[:n],hard[:n],wr),test=int(v[n:].sum()),scope_test=int((scope[n:]&v[n:]).sum()))
    rows={}
    for j,name in enumerate(['geography','by_receipt','only_real_position']):
        primary=bank[:3,j].sum(0)>=2
        extra=bank[3:,j].sum(0)
        checks=dict(primary=primary,first_extra=bank[3,j],second_extra=bank[4,j],either_extra=extra>0,
                    both_extra=extra==2,confirmed=primary&(extra>0),twice_confirmed=primary&(extra==2))
        rows[name]={k:measure(v) for k,v in checks.items()}
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,votes=bank,scope=scope,hard=hard)
    report=dict(results=rows,method='Fix the majority from the initial three genuine whole-order allocations. Refit with '
                'two fresh random booking allocations and independently route each test booking. Quantify replication '
                'for regional risk, receipt-stratified regional risk, and the comparison to scrambled cabin positions.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print({k:{d:(r['historical'],r['scope_test']) for d,r in v.items()} for k,v in rows.items()},flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
