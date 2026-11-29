"""Predict spending percentiles from separate bookings before learning transport outcomes."""
import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from complementary_error_coverage_n29 import votes
from coupled_service_champion_n29 import data
from paired_view_interactions_n28 import matrices


def bills(frame):
    amounts = frame[FEES].to_numpy()
    retail = amounts[:, [1, 2]].sum(1)
    personal = amounts[:, [0, 3, 4]].sum(1)
    return np.c_[amounts, retail, personal, retail + personal]


def estimate(x, amounts, t, q):
    # Separate folds supply the tree structure and empirical distributions.
    response = np.c_[np.log1p(np.nan_to_num(amounts)), amounts > 0]
    forest = ExtraTreesRegressor(n_estimators=24, min_samples_leaf=30,
                                 max_features=.75, random_state=29117, n_jobs=2)
    fit, pool = t
    forest.fit(x[fit], response[fit])
    leaves = forest.apply(x[pool])
    query = forest.apply(x[q])
    ranks = np.zeros((len(q), amounts.shape[1]))
    null = np.zeros_like(ranks)
    for j, col in enumerate(amounts.T):
        globally = np.sort(col[pool][np.isfinite(col[pool])])
        def percentile(value, sample):
            return (.5 + .5*(np.searchsorted(sample, value) +
                             np.searchsorted(sample, value, side='right')))/(1+len(sample))
        null[:, j] = percentile(col[q], globally)
        for k in range(query.shape[1]):
            for leaf in np.unique(query[:, k]):
                sub = np.flatnonzero(query[:, k] == leaf)
                samples = col[pool[leaves[:, k] == leaf]]
                samples = np.sort(samples[np.isfinite(samples)])
                # Shrink sparsely supported leaves toward the unconditional percentile.
                weight = len(samples)/(len(samples)+12)
                ranks[sub,j] += (weight*percentile(col[q[sub]], samples) +
                                 (1-weight)*null[sub,j])/query.shape[1]
    missing = ~np.isfinite(amounts[q])
    ranks[missing], null[missing] = .5, .5
    return ranks, null


def rank_views(frame):
    registry, _, berth, party = matrices(frame)
    x = np.c_[registry, berth, party]
    amounts = bills(frame)
    group = frame.PassengerId.str[:4].to_numpy()
    unique, inv = np.unique(group, return_inverse=True)
    bank = np.random.default_rng(29938).permutation(len(unique))[inv] % 5
    vals = np.empty((len(x), 2, 2, amounts.shape[1]))
    for k in range(5):
        q = np.flatnonzero(bank == k)
        for j in range(2):
            t = [np.flatnonzero(bank == (k+2*j+d)%5) for d in (1,2)]
            assert not np.isin(group[q], group[np.r_[t[0],t[1]]]).any()
            ranks, null = estimate(x, amounts, t, q)
            vals[q,j,0] = ranks
            vals[q,j,1] = null
    return x, amounts, vals


def score(x, amount, rank, y, t, q):
    raw = np.c_[x, np.log1p(np.nan_to_num(amount)), ~np.isfinite(amount)]
    results = []
    for j in range(2):
        scores = []
        for i in [1, 0]:
            design = np.c_[raw, rank[:,j,i]]
            scores.append(tree().fit(design[t], y[t]).predict(design[q], raw_score=True))
        results.append(np.column_stack(scores))
    return np.stack(results, axis=1)


def policies(scores, b, confidence):
    oriented = scores*np.where(b,-1.,1.)[:,None,None]
    null, cond = oriented[:,:,0], oriented[:,:,1]
    agree = (cond > 0).all(1)
    return dict(both=agree, controls_agree=agree & (null>0).all(1),
                new=agree & (null<=0).all(1),
                shift=agree & (cond-null>confidence[:,None]).all(1))


def run():
    f,y,g,ids,folds,conf,parent,masks,_ = data()
    x,amount,rank=rank_views(f)
    n=len(y)
    cache,report={},{}
    for tag,fold in folds.items():
        raw=np.empty((len(f),2,2))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(f))
            assert not np.isin(g[t],f.PassengerId.iloc[q].str[:4]).any()
            if k==8 and tag=='ordered':
                raw[q]=cache['random'][q]
            else:
                raw[q]=score(x,amount,rank,y,t,q)
        cache[tag]=raw
        b=parent[tag]
        missed=masks[tag]['hard'] & ~votes(tag,ids,y,b)[:n].any(1)
        pop=dict(masks[tag],previously_unreached=missed,
                 paid=masks[tag]['all'] & f.iloc[:n][FEES].gt(0).any(axis=1).to_numpy())
        rows={}
        for key,flag in policies(raw,b,conf).items():
            row={s:count(flag[:n],m,b[:n]!=y) for s,m in pop.items()}
            row['test']=int(flag[n:].sum())
            rows[key]=row
        report[tag]=rows
        print(tag,[(k,v['all'],v['previously_unreached'],v['test']) for k,v in rows.items()],flush=True)
    dst=ART/'nov29_honest_manifest_spend_percentiles'
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst/'aligned.npz',ids=ids,y=y,rank=rank,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/honest_manifest_spend_percentiles.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
