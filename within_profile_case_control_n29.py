"""Learn contextual evidence solely from opposite outcomes within matched passenger profiles."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from complementary_error_coverage_n29 import votes
from coupled_service_champion_n29 import data
from honest_profile_subdivisions_n29 import fields, profile_code
from paired_view_interactions_n28 import matrices


def design(frame):
    group = frame.PassengerId.str[:4]
    _, _, berth, party = matrices(frame)
    fees = frame[FEES]
    age = frame.Age.fillna(-1).to_numpy()
    n = group.map(group.value_counts()).to_numpy()
    context = np.c_[berth, party, (n == 1)[:,None]*berth, frame.CryoSleep.eq(True).to_numpy()[:,None]*berth]
    raw = fields(frame)[2]
    family = np.c_[fees.iloc[:, [1, 2]].gt(0).any(axis=1), fees.iloc[:, [0, 3, 4]].gt(0).any(axis=1)]
    broad = profile_code(frame.HomePlanet, frame.CryoSleep, np.digitize(age, [0,13,22,45]), n==1, *family.T)
    return context, [raw[0], raw[1], broad]


def estimate(x, cells, y, g, t, q):
    # Learn only comparisons of different-label passengers in different orders.
    # Cap per-cell pairs so common profiles cannot dominate the fitted slopes.
    rng = np.random.default_rng(29927)
    code = cells[t]
    classes = int(cells.max()) + 1
    size = np.bincount(code, minlength=classes)
    successes = np.bincount(code, weights=y[t], minlength=classes)
    idx = np.argsort(code, kind='stable')
    boundaries = np.r_[0, np.cumsum(size)]
    pairs = []
    for c in np.flatnonzero((successes > 0) & (successes < size)):
        pool = t[idx[boundaries[c]:boundaries[c+1]]]
        yes, no = pool[y[pool]], pool[~y[pool]]
        if len(yes)*len(no) <= 64:
            pos, neg = np.repeat(yes, len(no)), np.tile(no, len(yes))
        else:
            pos, neg = rng.choice(yes, 64), rng.choice(no, 64)
        keep = g[pos] != g[neg]
        if keep.any():
            pairs.append(x[pos[keep]] - x[neg[keep]])
    delta = np.vstack(pairs)
    learner = LogisticRegression(fit_intercept=False,C=.1,solver='lbfgs',max_iter=300)
    learner.fit(np.r_[delta,-delta],np.r_[np.ones(len(delta)),np.zeros(len(delta))])
    utility = x @ learner.coef_[0]
    # The cell intercept reproduces the observed, smoothed training outcome rate.
    rate = (successes + 2*y[t].mean())/(size+2)
    midpoint = logit(rate)
    lo, hi = midpoint - abs(utility[t]).max(), midpoint + abs(utility[t]).max()
    for _ in range(30):
        mid = (lo+hi)/2
        mass = np.bincount(code, weights=expit(utility[t]+mid[code]), minlength=classes)
        below = mass < rate * size
        lo, hi = np.where(below,mid,lo),np.where(below,hi,mid)
    c = cells[q]
    basic = midpoint[c]
    fitted = np.where(size[c]>0,utility[q]+(lo[c]+hi[c])/2,basic)
    return np.column_stack([basic,fitted,size[c]])


def policies(raw,b,conf):
    sign = np.where(b,-1.,1.)[:,None]
    basic, fitted = raw[:,:,0]*sign, raw[:,:,1]*sign
    size = raw[:,:,2]
    voice = (size>=2) & (fitted>0) & (fitted-basic>conf[:,None])
    first = np.argmax(size>=2,axis=1)
    rows = np.arange(len(b))
    return dict(exact=voice[:,0], binned=voice[:,1], broad=voice[:,2],
                narrowest=voice[rows,first], two_scales=voice.sum(1)>=2)


def run():
    f,y,g,ids,folds,conf,parent,masks,_ = data()
    n = len(y)
    x,codes = design(f)
    cache,report={},{}
    for tag,fold in folds.items():
        raw=np.empty((len(f),3,3))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(f))
            assert not np.isin(g[t],f.PassengerId.iloc[q].str[:4]).any()
            if k==8 and tag=='ordered':
                raw[q]=cache['random'][q]
            else:
                for j,code in enumerate(codes):
                    raw[q,j] = estimate(x,code,y,g,t,q)
        cache[tag]=raw
        b=parent[tag]
        target=masks[tag]['hard'] & ~votes(tag,ids,y,b)[:n].any(1)
        scopes=dict(masks[tag],previously_unreached=target)
        rows={}
        for name,flag in policies(raw,b,conf).items():
            row={s:count(flag[:n],m,b[:n]!=y) for s,m in scopes.items()}
            row['test']=int(flag[n:].sum())
            rows[name]=row
        report[tag]=rows
        print(tag,[(s,r['all'],r['previously_unreached'],r['test']) for s,r in rows.items()],flush=True)
    dst=ART/'nov29_within_profile_case_control'
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst/'aligned.npz',ids=ids,y=y,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/within_profile_case_control.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
