"""Learn when retaining the largest service charge reduces accuracy on previously unseen bookings."""
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from audit_shared_failure_directions_n29 import test_consensus
from budget_matched_receipt_replacements_n30 import bill_features
from paired_view_interactions_n28 import matrices
from remaining_shared_misses_after_panels_n29 import repeated_objections
from three_tied_releases_n30 import data

OUT = ART / 'nov30_suppress_misleading_dominant_charge'


def representations(frame):
    reg, _, berth, party = matrices(frame)
    amount = frame[FEES].fillna(0).to_numpy()
    top = amount.argmax(1)
    tail = amount.copy()
    maxima = amount.max(1)
    # Remove all tied maxima so the retained receipt never includes a largest charge.
    tail[amount == maxima[:, None]] = 0.
    paid = maxima > 0
    group = frame.PassengerId.str[:4].to_numpy()
    ctx = np.c_[reg, berth, party, frame[FEES].isna()]
    full = np.c_[ctx, bill_features(amount)]
    small = np.c_[ctx, bill_features(tail)]
    features = np.c_[reg, berth, party[:, :4], np.eye(5)[top], np.log1p(maxima), np.log1p(tail.max(1)),
                     maxima / amount.sum(1).clip(min=1), (amount > 0).sum(1), (amount == maxima[:, None]).sum(1)]
    return full, small, features, group, top, paid


def gate(design, probability, labels, training, query):
    # A bounded convex combination is fitted on expert predictions obtained without
    # the calibration booking. Both experts and the input scores are fixed here.
    a, b = probability.T
    delta = b-a
    def objective(beta):
        weight = expit(design[training] @ beta)
        p = (a[training] + weight * delta[training]).clip(1.e-6, 1-1.e-6)
        y = labels[training]
        loss = -(y*np.log(p) + (1-y)*np.log1p(-p)).sum()
        d = (p-y)/(p*(1-p)) * delta[training] * weight * (1-weight)
        return loss + 5*np.dot(beta, beta), design[training].T@d + 10*beta
    theta = minimize(objective, np.zeros(design.shape[1]), jac=True, method='L-BFGS-B')
    if not theta.success:
        raise RuntimeError(theta.message)
    return expit(design[query]@theta.x)


def fit(full, small, gate_x, groups, top, y, t, q):
    assert not np.isin(groups[t], groups[q]).any()
    a = np.zeros((len(t), 2))
    query = []
    for grow, cal in GroupKFold(3, shuffle=True, random_state=30281).split(t, groups=groups[t]):
        rows = np.r_[t[cal], q]
        predictions = []
        for x in (full, small):
            clf = tree().fit(x[t[grow]], y[t[grow]])
            predictions.append(clf.predict_proba(x[rows])[:, 1])
        scores = np.stack(predictions, axis=1)
        a[cal] = scores[:len(cal)]
        query.append(scores[len(cal):])
    b = np.mean(query, axis=0)
    prob = np.vstack([a, b])
    local, future = np.arange(len(t)), np.arange(len(t), len(prob))
    cov = gate_x[np.r_[t, q]]
    odds = logit(prob.clip(.005,.995))
    cov = np.c_[cov, odds, abs(odds[:,1]-odds[:,0])]
    x = np.c_[np.ones(len(cov)), ((cov-cov[local].mean(0))/cov[local].std(0).clip(.25)).clip(-6,6)]
    y0 = np.r_[y[t], np.zeros(len(q), bool)]
    plan = local.copy()
    rng = np.random.default_rng(30317)
    for category in np.unique(top[t]):
        ix = np.flatnonzero(top[t] == category)
        plan[ix] = rng.permutation(ix)
    perm = np.r_[plan, future]
    fixed = gate(x[:, :1],prob,y0,local,future)
    real = gate(x,prob,y0,local,future)
    null = gate(x,prob[perm],y0[perm],local,future)
    mixed = [b[:,0] + weight * (b[:,1] - b[:,0]) for weight in [fixed, real, null]]
    return np.c_[logit(np.c_[b, *mixed].clip(.0001,.9999)), real]


def decisions(raw, parent, conf):
    full, tail, constant, adaptive, placebo = raw[:,:5].T * np.where(parent, -1., 1.)
    revise = (adaptive > 0) & (full <= 0)
    return dict(tail=tail>0, network=adaptive>0, over_full=revise, over_constant=revise & (constant<=0),
                over_placebo=revise & (placebo<=0) & (constant<=0),
                above_margin=revise & (adaptive-full > conf) & (adaptive-placebo > conf))


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same = data()
    full,small,x,groups,top,paid = representations(f)
    n = len(y)
    core, earlier = repeated_objections(f,y,ids,folds,conf,base,masks,solo,same)
    hard_test = test_consensus(f,y,ids)
    OUT.mkdir(exist_ok=True)
    report = dict(method='Full-receipt and largest-charge-removed experts share all other features. Three inner '
        'whole-booking splits supply predictions for fitting the mixture weight under log loss. Compare a '
        'constant weight, a passenger-specific weight, and a control permuting the paired outcomes and expert '
        'predictions within the dominant service during calibration. The held bookings have no labels in any fit.', splits={})
    for tag,fold in folds.items():
        raw = np.zeros((len(ids),6))
        for k in range(9):
            t=np.flatnonzero((fold!=k)&paid[:n])
            q=np.flatnonzero((fold==k)&paid[:n]) if k<8 else n+np.flatnonzero(paid[n:])
            path=OUT/(f'{tag}_{k}.npz' if k<8 else 'test.npz')
            if not path.exists():
                np.savez_compressed(path,t=t,ids=ids[q],labels=y[t],scores=fit(full,small,x,groups,top,y,t,q))
            with np.load(path) as z:
                for key,v in [('t',t),('ids',ids[q]),('labels',y[t])]:
                    np.testing.assert_array_equal(z[key],v)
                raw[q]=z['scores']
        parent=base[tag]
        rows={}
        for name, flag in decisions(raw,parent,conf).items():
            flag &= paid & same[tag]
            row={s:count(flag[:n],m,parent[:n]!=y) for s,m in dict(all=masks[tag]['all'],new_orders=masks[tag]['new_orders'],
                 common=core,unchallenged=core&~earlier.any(1),personal=core&paid[:n]&np.isin(top[:n],[0,3,4])).items()}
            row.update(test=int(flag[n:].sum()),hard_test=int((flag[n:]&hard_test).sum()))
            rows[name]=row
        report['splits'][tag]=rows
        print(tag,[(k,v['all'],v['personal'],v['test']) for k,v in rows.items()],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/suppress_misleading_dominant_charge_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
