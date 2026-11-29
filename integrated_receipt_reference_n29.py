"""Re-anchor a direct outcome prediction by integrating plausible whole receipts for the same profile."""
import json

import numpy as np
from scipy.special import logit
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, FEES, count, tree
from complementary_error_coverage_n29 import votes
from coupled_service_champion_n29 import data
from paired_view_interactions_n28 import matrices


def context_and_donors(frame):
    reg, _, berth, party = matrices(frame)
    parts = [reg, berth, party]
    geometry = np.column_stack([p / np.sqrt(p.var(0).sum()).clip(.1) for p in parts])
    groups = frame.PassengerId.str[:4].to_numpy()
    # Only raw passenger records enter the donor pool. Outcomes never enter the search.
    pool = NearestNeighbors(n_neighbors=50,algorithm='brute',n_jobs=1).fit(geometry).kneighbors(geometry,return_distance=False)
    donors = np.stack([row[groups[row]!=groups[i]][:32] for i,row in enumerate(pool)])
    assert donors.shape == (len(frame),32)
    return np.column_stack(parts), frame[FEES].to_numpy(), donors


def encode(amount):
    fees = np.nan_to_num(amount)
    return np.column_stack([np.log1p(fees), ~np.isfinite(amount), np.log1p(fees.sum(1)),
                            np.log1p(fees[:, [0,3,4]].sum(1)), np.log1p(fees[:, [1,2]].sum(1))])


def score(x,amount,donors,y,t,q):
    design=np.c_[x,encode(amount)]
    full=tree().fit(design[t],y[t])
    direct=full.predict(design[q],raw_score=True)
    prior=tree().fit(x[t],y[t]).predict(x[q],raw_score=True)
    corrected=[]
    for bank in range(2):
        idx=donors[q,bank::2]
        predictions=[]
        for joint in (False,True):
            take=amount[idx].copy()
            if not joint:
                for j in range(1,5):
                    take[:,:,j]=np.roll(take[:,:,j],3*j,axis=1)
            # The intact and recombined banks share every marginal value for each passenger.
            if not joint:
                np.testing.assert_array_equal(np.sort(take,axis=1),np.sort(amount[idx],axis=1))
            predicted=[]
            for start in range(0,len(q),192):
                block=take[start:start+192]
                ctx=np.repeat(x[q[start:start+len(block)]],idx.shape[1],axis=0)
                probability=full.predict_proba(np.c_[ctx,encode(block.reshape(-1,5))])[:,1]
                predicted.extend(probability.reshape(len(block),-1).mean(1))
            comparisons=logit(np.clip(predicted,1.e-6,1-1.e-6))
            predictions.append(prior+direct-comparisons)
        corrected.append(np.column_stack([direct,prior,*predictions]))
    return np.stack(corrected,axis=1)


def policies(raw,baseline,confidence):
    s=raw*np.where(baseline,-1.,1.)[:,None,None]
    direct,prior,independent,joint = (s[:,:,i] for i in range(4))
    turned=(joint>0).all(1)
    return dict(direct=direct[:,0]>0, recalibrated=turned,
                over_direct=turned & (direct<=0).all(1),
                new_from_dependence=turned & (independent<=0).all(1),
                dependence_increment=turned & (joint-independent>confidence[:,None]).all(1),
                prior_confirmed=turned & (joint-independent>confidence[:,None]).all(1) & (prior>0).all(1))


def run():
    frame,y,g,ids,folds,conf,parent,masks,_=data()
    x,amount,donors=context_and_donors(frame)
    n=len(y)
    cache,report={},{}
    for tag,fold in folds.items():
        raw=np.empty((len(frame),2,4))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(frame))
            assert not np.isin(g[t],frame.PassengerId.iloc[q].str[:4]).any()
            if k==8 and tag=='ordered':
                raw[q]=cache['random'][q]
            else:
                raw[q]=score(x,amount,donors,y,t,q)
        cache[tag]=raw
        b=parent[tag]
        missed=masks[tag]['hard'] & ~votes(tag,ids,y,b)[:n].any(1)
        pop=dict(masks[tag],previously_unreached=missed)
        rows={}
        for name,flag in policies(raw,b,conf).items():
            row={s:count(flag[:n],m,b[:n]!=y) for s,m in pop.items()}
            row['test']=int(flag[n:].sum())
            rows[name]=row
        report[tag]=rows
        print(tag,[(k,v['all'],v['previously_unreached'],v['test']) for k,v in rows.items()],flush=True)
    dst=ART/'nov29_integrated_receipt_reference'
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst/'aligned.npz',ids=ids,y=y,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/integrated_receipt_reference.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
