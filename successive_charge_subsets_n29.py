"""Estimate class-conditional spending distributions through successively higher service thresholds."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, FEES, count, data, tree
from paired_view_interactions_n28 import matrices

BITS = 1 << np.arange(5)
STATES = (np.arange(32)[:, None] & BITS) != 0


def transition(prev, nxt, context, t, q):
    refs = np.unique(context)
    tables = np.bincount((context[t]*32+prev[t])*32+nxt[t], minlength=len(refs)*1024).reshape(-1, 32, 32)
    eligible = STATES[prev[t]].sum(axis=0)
    rate = (STATES[nxt[t]].sum(axis=0)+.5)/(eligible+1)
    levels = np.zeros((len(q), 2))
    for before in np.unique(prev[q]):
        rows = np.flatnonzero(prev[q] == before)
        valid = np.flatnonzero((np.arange(32) & before) == np.arange(32))
        active = STATES[before]
        combinations = STATES[valid][:, active]
        initial = np.prod(np.where(combinations, rate[active], 1-rate[active]), axis=1)
        global_counts = tables[:, before, valid].sum(axis=0)
        pooled = global_counts + 18*initial
        pooled /= pooled.sum()
        local_counts = tables[:, before, valid]
        mass = local_counts + 24*pooled
        mass /= mass.sum(axis=1, keepdims=True)
        marginal = mass @ combinations
        observed = STATES[nxt[q[rows]]][:, active]
        ctx = context[q[rows]]
        assert np.isin(nxt[q[rows]], valid).all()
        levels[rows, 0] = np.log(np.where(observed, marginal[ctx], 1-marginal[ctx]).clip(1e-12)).sum(1)
        levels[rows, 1] = np.log(mass[ctx, np.searchsorted(valid, nxt[q[rows]])].clip(1e-12))
    return levels


def scores(frame, x, bills, context, y, t, q):
    prior = tree().fit(x[t], y[t]).predict(x[q], raw_score=True)
    cuts = np.array([np.quantile(bills[t, j][bills[t, j] > 0], [.25,.5,.75]) for j in range(5)]).T
    states = [np.isfinite(bills) @ BITS, (bills > 0) @ BITS]
    states.extend((bills > cutoff) @ BITS for cutoff in cuts)
    by_outcome = []
    for label in [False, True]:
        training = t[y[t] == label]
        by_outcome.append(np.stack([transition(a, b, context, training, q)
                                    for a, b in zip(states[:-1], states[1:])], axis=1))
    likelihood = by_outcome[1] - by_outcome[0]
    return np.c_[prior, likelihood.reshape(len(q), 8)]


def flags(scores, parent, confidence):
    prior = scores[:,0]
    stages = scores[:,1:].reshape(-1, 4, 2)
    log_ratio = stages[:,:,1] - stages[:,:,0]
    final = prior + stages[:,:,1].sum(1)
    margin = np.where(parent, 1., -1.) * confidence
    oppose = (final >= 0) != parent
    all_stages = oppose & ((margin + log_ratio.sum(1) >= 0) != parent)
    refinement = all_stages & ((margin + log_ratio[:,1:].sum(1) >= 0) != parent)
    return dict(all_stages=all_stages, amount_refinement=refinement,
                incidence_only=oppose & ((margin + log_ratio[:,0] >= 0) != parent))


def run():
    frame, y, g, ids, folds, conf, base, masks, solo = data()
    n = len(y)
    bills = frame[FEES].to_numpy(float)
    context = frame.groupby(['HomePlanet','CryoSleep'], dropna=False, sort=True).ngroup().to_numpy()
    reg, _, berth, party = matrices(frame)
    x = np.c_[reg, berth, party[:,:2], ~np.isfinite(bills)]
    report, cache = {}, {}
    for tag, fold in folds.items():
        raw = np.empty((len(frame), 9))
        for k in range(9):
            t = np.flatnonzero(fold != k)
            q = np.flatnonzero(fold == k) if k < 8 else np.arange(n, len(ids))
            assert not np.isin(g[t], frame.PassengerId.iloc[q].str[:4]).any()
            if k == 8 and tag == 'ordered':
                raw[q] = cache['random'][q]
            else:
                raw[q] = scores(frame, x, bills, context, y, t, q)
        assert np.isfinite(raw).all()
        result = {}
        for name, flip in flags(raw, base[tag], conf).items():
            wrong = base[tag][:n] != y
            result[name] = {s: count(flip[:n], mask, wrong) for s, mask in masks[tag].items()}
            result[name]['test'] = int(flip[n:].sum())
            result[name]['paying'] = count(flip[:n], masks[tag]['all'] & (bills[:n]>0).any(1), wrong)
        cache[tag] = raw
        report[tag] = result
        print(tag, [(s,r['all'],r['hard']) for s,r in result.items()], flush=True)
    out = ART / 'nov29_successive_charge_subsets'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / 'aligned.npz', ids=ids, y=y, **cache)
    (ROOT / 'reports/nov23_matched_learning_curve/successive_charge_subsets.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    with threadpool_limits(2):
        run()
