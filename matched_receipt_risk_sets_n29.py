"""Learn exceptions from matched case/control sets and restore their absolute odds on disjoint bookings."""
import json

import numpy as np
from scipy.special import logsumexp, softmax
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from paired_view_interactions_n28 import matrices
from remaining_shared_misses_after_panels_n29 import repeated_objections
from tied_cabin_age_releases_n29 import data


def design(frame):
    amounts = frame[FEES].fillna(0).to_numpy()
    maximum = amounts.max(1)
    service = np.where(maximum > 0, amounts.argmax(1), -1)
    dom = np.ones(len(frame), int)
    dom[service < 0] = 0
    dom[np.isin(service, [0, 3, 4])] = 2
    return np.column_stack(matrices(frame)), service, dom, np.log1p(maximum), frame.HomePlanet.fillna('?').to_numpy()


def choices(t, q, service, size, planet, groups, k):
    # Match on the actual largest service, prefer same origin, then match its value.
    # Every selected passenger represents a distinct other booking.
    result = []
    by_service = {j: t[service[t] == j] for j in np.unique(service[q])}
    for row in q:
        bank = by_service[service[row]]
        distance = abs(size[row] - size[bank]) + 1.5*(planet[row] != planet[bank])
        ranked = np.lexsort((bank, abs(groups[bank].astype(int) - int(groups[row])), distance))
        pool = bank[ranked]
        pool = pool[groups[pool] != groups[row]]
        _, first = np.unique(groups[pool], return_index=True)
        result.append(pool[np.sort(first)[:k]])
    if any(len(a) < k for a in result):
        raise ValueError('Incomplete matched bank')
    return np.stack(result)


def estimate(x, event, bank, rows, service, size, planet, groups):
    cases = bank[event[bank]]
    controls = bank[~event[bank]]
    negatives = choices(controls, cases, service, size, planet, groups, 8)
    pairs = np.column_stack([cases, negatives])
    unique, local = np.unique(pairs, return_inverse=True)
    local = local.reshape(pairs.shape)
    target = np.zeros_like(pairs, dtype=float)
    target[:, 0] = 1
    current = np.zeros(len(unique))
    query = np.zeros(len(rows))
    for k in range(45):
        probs = softmax(current[local], axis=1)
        grad = np.bincount(local.ravel(), weights=(target-probs).ravel(), minlength=len(unique))
        curve = np.bincount(local.ravel(), weights=(probs*(1-probs)).ravel(), minlength=len(unique))
        weak = DecisionTreeRegressor(max_leaf_nodes=8, min_samples_leaf=24, random_state=k)
        weak.fit(x[unique], grad / (curve+.15), sample_weight=curve+.15)
        current += .075*weak.predict(x[unique])
        query += .075*weak.predict(x[rows])
    return query


def fit(x, event, t, q, service, size, planet, groups):
    results = []
    for grow, cal in GroupKFold(2, shuffle=True, random_state=30097).split(t,groups=groups[t]):
        a, c = t[grow], t[cal]
        samples = np.r_[c,q]
        assert not np.isin(groups[a],groups[samples]).any()
        assert not np.isin(groups[c],groups[q]).any()
        score = estimate(x,event,a,samples,service,size,planet,groups)
        local = choices(c,q,service,size,planet,groups,48)
        # A separate population estimates the prior odds and exponential tilt normalizer.
        v = score[np.searchsorted(c,local)]
        neg = ~event[local]
        prior = np.log((1+(~neg).sum(1))/(1+neg.sum(1)))
        norm = logsumexp(np.where(neg,v,-np.inf),axis=1)-np.log(neg.sum(1).clip(1))
        # With no observed negative, retain the smoothed matching-cell estimate.
        corrected = prior + np.where(neg.any(1),score[len(c):] - norm,0.)
        direct = tree().fit(x[a],event[a]).predict(x[q],raw_score=True)
        results.append(np.column_stack([prior,corrected,direct]))
    return np.stack(results,axis=1)


def run():
    f,y,_,ids,folds,conf,base,masks,solo,same=data()
    n=len(y)
    x,service,dom,size,planet=design(f)
    groups=f.PassengerId.str[:4].to_numpy()
    eligible=dom!=1
    event=y^(dom[:n]==0)
    core,repeated=repeated_objections(f,y,ids,folds,conf,base,masks,solo,same)
    untouched=core & ~repeated.any(1)
    out=ART/'nov29_matched_receipt_risk_sets'
    out.mkdir(exist_ok=True)
    report=dict(method='Boost a conditional likelihood with one unexpected outcome against eight expected controls matched by largest service, origin and charge size from different bookings. Take the average over two disjoint training/calibration panel rotations. Estimate local absolute odds on independent bookings with a control-density normalization. Zero-service ties use the nearest booking numbers and each booking votes once.',protocols={})
    for tag,fold in folds.items():
        raw=np.zeros((len(ids),2,3))
        for k in range(9):
            t=np.flatnonzero((fold!=k)&eligible[:n])
            q=np.flatnonzero((fold==k)&eligible[:n]) if k<8 else n+np.flatnonzero(eligible[n:])
            path=out/(f'{tag}_{k}.npz' if k<8 else 'test.npz')
            if not path.exists():
                a=fit(x,event,t,q,service,size,planet,groups)
                np.savez_compressed(path,t=t,q=q,ids=ids[q],labels=y[t],score=a)
            with np.load(path) as z:
                for key,val in [('t',t),('q',q),('ids',ids[q]),('labels',y[t])]:
                    np.testing.assert_array_equal(z[key],val)
                raw[q]=z['score']
        assert np.isfinite(raw).all()
        b=base[tag]
        orientation=np.where(b^(dom==0),-1.,1.)
        signed=raw*orientation[:,None,None]
        prior,corrected,direct=signed.mean(1).T
        new=(corrected>0)&(prior<=0)
        stable=(signed[:,:,1]>0).all(1)
        rules=dict(matched=prior>0,conditional=corrected>0,added=new,
                   replicated=stable&new,over_both=stable&new&(direct<=0),
                   agreeing_tree=stable&new&(direct>0))
        rows={}
        for key,selection in rules.items():
            rows[key]={}
            for name,population in [('zero',dom==0),('personal',dom==2),('both',eligible)]:
                change=selection&population&same[tag]
                scopes=dict(masks[tag],unreached=untouched)
                row={s:count(change[:n],m,y!=b[:n]) for s,m in scopes.items()}
                row['test']=int(change[n:].sum())
                rows[key][name]=row
        report['protocols'][tag]=rows
        print(tag,[(k,v['both']['all'],v['both']['unreached'],v['both']['test']) for k,v in rows.items()],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/matched_receipt_risk_sets.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
