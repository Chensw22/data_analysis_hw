"""Estimate directional outcome evidence from passengers with uniformly more or less favorable bills."""
import json

import numpy as np
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, FEES, count, tree
from complementary_error_coverage_n29 import votes
from coupled_service_champion_n29 import data
from paired_view_interactions_n28 import matrices


def context(frame):
    reg,_,berth,party=matrices(frame)
    parts=[reg,berth,party]
    return np.c_[reg,berth,party],np.column_stack([v/np.sqrt(v.var(0).sum()).clip(.1) for v in parts])


def data_views(frame):
    amount=frame[FEES].to_numpy()
    return [amount*np.array([-1,1,1,-1,-1]),
            np.c_[amount[:,[1,2]].sum(1),-amount[:,[0,3,4]].sum(1)]]


def fit(x,geo,views,y,t,q):
    prior=tree().fit(x[t],y[t]).predict_proba(x[q])[:,1]
    nn=NearestNeighbors(n_neighbors=512,algorithm='brute',n_jobs=1).fit(geo[t])
    pool=t[nn.kneighbors(geo[q],return_distance=False)]
    results=[]
    for values in views:
        width=[]
        for neighbors in (128,512):
            ids=pool[:,:neighbors]
            low,high=[],[]
            for i in range(0,len(q),256):
                local=ids[i:i+256]
                focal=values[q[i:i+len(local)],None,:]
                comp=values[local]
                # Every observed focal dimension must be observed in comparison donors.
                observed=np.isfinite(focal)
                visible=(~observed|np.isfinite(comp)).all(2) & observed.any(2)
                lower=visible & ((~observed)|(comp<=focal)).all(2) & (comp<focal).any(2)
                upper=visible & ((~observed)|(comp>=focal)).all(2) & (comp>focal).any(2)
                # Shrink rare comparisons to context risk. Tied receipts do not vote.
                p=prior[i:i+len(local)]
                for mask,bucket in ((lower,low),(upper,high)):
                    k=mask.sum(1)
                    out=((mask*y[local]).sum(1)+10*p)/(k+10)
                    bucket.extend(np.c_[out,k])
            width.append(np.column_stack([low,high,prior]))
        results.append(np.stack(width,axis=1))
    return np.stack(results,axis=1)


def policies(raw,b):
    lower,nlow,upper,nhigh,prior=[raw[:,:,:,i] for i in range(5)]
    parent=b[:,None,None]
    select=np.where(parent,(upper<.5)&(nhigh>=5),(lower>.5)&(nlow>=5))
    control=(prior>=.5)!=parent
    ordered=select & (lower<=upper)
    return dict(any=select.any((1,2)), replicated=select.all((1,2)),
                consistent=ordered.all((1,2)), added_over_context=(ordered & ~control).all((1,2)),
                both_sides_confirm=(ordered & (nlow>=5) & (nhigh>=5)).all((1,2)))


def run():
    frame,y,g,ids,folds,conf,base,masks,_=data()
    x,geo=context(frame)
    views=data_views(frame)
    n=len(y)
    cache,report={},{}
    for tag,fold in folds.items():
        raw=np.empty((len(frame),2,2,5))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(frame))
            assert not np.isin(g[t],frame.PassengerId.iloc[q].str[:4]).any()
            if k==8 and tag=='ordered':
                raw[q]=cache['random'][q]
            else:
                raw[q]=fit(x,geo,views,y,t,q)
        cache[tag]=raw
        b=base[tag]
        missed=masks[tag]['hard'] & ~votes(tag,ids,y,b)[:n].any(1)
        pop=dict(masks[tag],previously_unreached=missed)
        rows={}
        for key,flag in policies(raw,b).items():
            row={s:count(flag[:n],m,b[:n]!=y) for s,m in pop.items()}
            row['test']=int(flag[n:].sum())
            rows[key]=row
        report[tag]=rows
        print(tag,[(k,v['all'],v['previously_unreached'],v['test']) for k,v in rows.items()],flush=True)
    dst=ART/'nov29_ordered_receipt_comparisons'
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst/'aligned.npz',ids=ids,y=y,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/ordered_receipt_comparisons.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
