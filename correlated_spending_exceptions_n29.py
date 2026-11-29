"""Distinguish orders sharing a transport tendency from orders whose members break spending expectations together."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from paired_view_interactions_n28 import matrices
from tied_cabin_age_releases_n29 import data


def design(frame):
    val = frame[FEES].fillna(0).to_numpy()
    paid = val.max(1) > 0
    personal = paid & np.isin(val.argmax(1), [0, 3, 4])
    # Fit all orders. Retail-dominant spenders form their own segment and follow
    # the nonzero default for fitting. Report both target domains separately.
    features = np.c_[~paid, personal, frame.CryoSleep.eq(True), frame.Age.lt(13),
                     frame.HomePlanet.eq('Europa'), frame.HomePlanet.eq('Mars'), frame.Cabin.isna(),
                     frame[FEES].isna().any(axis=1), np.log1p(val.sum(1)) / 6]
    _, inv, sizes = np.unique(frame.PassengerId.str[:4], return_inverse=True, return_counts=True)
    group = pd.DataFrame(features).groupby(inv).mean().to_numpy()[inv]
    group = np.c_[np.ones(len(inv)), np.log1p(sizes[inv]), group]
    return np.c_[np.ones(len(inv)), features, group[:, 1:]], group, inv, paid, personal


def fit_state(local, group, inv, baseline, y, t, q, shift, linked):
    xi, xg = local[t], group[t]
    _, first, index = np.unique(inv[t], return_index=True, return_inverse=True)
    if not linked:
        first = index = np.arange(len(t))
    xg = xg[first]
    d, p = xi.shape[1], xg.shape[1]
    initial = np.zeros(d+p+1)
    initial[d], initial[-1] = -1.5, 1.0
    def fitloss(w):
        z = baseline[t] + xi @ w[:d]
        r = xg @ w[d:-1]
        val = np.logaddexp(0, w[-1])
        h = z + shift[t] * val
        low = np.bincount(index, weights=y[t]*z-np.logaddexp(0,z)) - np.logaddexp(0,r)
        high = np.bincount(index, weights=y[t]*h-np.logaddexp(0,h)) - np.logaddexp(0,-r)
        mix = np.logaddexp(low, high)
        resp = np.exp(high-mix)
        e1 = resp[index] * (expit(h)-y[t])
        e0 = (1-resp[index]) * (expit(z)-y[t])
        grad = np.r_[xi.T @ (e0+e1), xg.T @ (expit(r)-resp), (e1 @ shift[t]) * expit(w[-1])]
        delta = w-initial
        return -mix.sum()+3*(delta@delta), grad+6*delta
    opt = minimize(fitloss, initial, jac=True, method='L-BFGS-B', options={'maxiter':400,'ftol':1.e-10})
    if not opt.success:
        raise RuntimeError(opt.message)
    w = opt.x
    # No labels for any member of a held order are available. Marginalize its state.
    p1 = expit(group[q] @ w[d:-1])
    z = baseline[q] + local[q] @ w[:d]
    alternative = expit(z + shift[q]*np.logaddexp(0,w[-1]))
    return logit(((1-p1)*expit(z)+p1*alternative).clip(.0001,.9999))


def run():
    f, y, g, ids, folds, conf, base, masks, solo, same = data()
    n = len(y)
    x = np.column_stack(matrices(f))
    local, group, inv, paid, personal = design(f)
    shift = np.where(paid, 1., -1.)
    out = ART / 'nov29_correlated_spending_exceptions'
    out.mkdir(exist_ok=True)
    report = dict(design='The binary latent state is shared by a booking and simultaneously increases transport odds for paying passengers and decreases them for zero-recorded-spend passengers. Fit the state prior on unlabeled booking attributes; integrate over it at inference. Compare identical passenger-level independent states and a booking state increasing transport for everyone. Starting log-odds for calibration are strictly within-booking-cross-fitted.', splits={})
    for tag, fold in folds.items():
        scores = np.empty((len(ids), 4))
        for k in range(9):
            t = np.flatnonzero(fold != k)
            q = np.flatnonzero(fold == k) if k < 8 else np.arange(n, len(ids))
            path = out / (f'{tag}_{k}.npz' if k < 8 else 'test.npz')
            if not path.exists():
                z = np.empty(len(ids))
                parts = []
                for a, h in GroupKFold(3, shuffle=True, random_state=30957).split(t, groups=g[t]):
                    assert not np.isin(inv[t[a]], inv[np.r_[t[h], q]]).any()
                    treefit = tree().fit(x[t[a]], y[t[a]])
                    p = treefit.predict(x[np.r_[t[h], q]], raw_score=True)
                    z[t[h]] = p[:len(h)]
                    parts.append(p[len(h):])
                z[q] = np.mean(parts, axis=0)
                cols = [fit_state(local, group, inv, z, y, t, q, direction, linked) for direction, linked in
                        [(shift, False), (np.ones(len(ids)), True), (shift, True)]]
                np.savez_compressed(path, t=t, q=q, y=y[t], ids=ids[q], scores=np.column_stack([z[q], *cols]))
            with np.load(path) as cache:
                for key, v in [('t',t),('q',q),('y',y[t]),('ids',ids[q])]:
                    np.testing.assert_array_equal(cache[key],v)
                scores[q] = cache['scores']
        b = base[tag]
        z, independent, ordinary_group, shared = (scores * np.where(b,-1.,1.)[:,None]).T
        rules = dict(all=shared>0, changes_group_type=(shared>0)&(ordinary_group<=0),
                     beyond_independent=(shared>0)&(independent<=0),
                     both_controls=(shared>0)&(ordinary_group<=0)&(independent<=0),
                     beats_margin=(shared>0)&(shared-independent>conf)&(shared-ordinary_group>conf))
        result = {}
        for name, active in rules.items():
            domains = {}
            for code, domain in dict(all=np.ones(len(f),bool), zero=~paid, personal=personal, target=~paid|personal).items():
                flag = active & domain & same[tag]
                row = {s:count(flag[:n],m,b[:n]!=y) for s,m in masks[tag].items()}
                row['test_changes'] = int(flag[n:].sum())
                domains[code] = row
            result[name] = domains
        report['splits'][tag] = result
        print(tag, [(k,v['target']['all'],v['target']['hard'],v['target']['test_changes']) for k,v in result.items()],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/correlated_spending_exceptions.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
