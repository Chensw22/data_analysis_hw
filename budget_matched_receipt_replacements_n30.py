"""Estimate the information in a real receipt relative to matched allocations of the same budget."""
import json

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from audit_shared_failure_directions_n29 import test_consensus
from paired_view_interactions_n28 import matrices
from remaining_shared_misses_after_panels_n29 import repeated_objections
from three_tied_releases_n30 import data

OUT = ART / 'nov30_budget_matched_receipt_replacements'
DONORS = 12


def bill_features(amount):
    total = amount.sum(axis=1).clip(min=1)
    return np.c_[np.log1p(amount), np.sqrt(amount / total[:, None]), amount > 0]


def matches(amount, missing, groups, home, t, queries, exact):
    total = amount.sum(1)
    positive = amount > 0
    size = positive.sum(1)
    pattern = positive @ (2 ** np.arange(amount.shape[1]))
    unavailable = missing @ (2 ** np.arange(amount.shape[1]))
    largest = amount.argmax(1)
    donors = np.zeros((len(queries), DONORS), int)
    support = np.zeros(len(queries), int)
    log_amount = np.log1p(total)
    # An exact donor preserves every used service and the largest service. A loose
    # donor may change service names, but may never allocate to a missing service.
    for j, i in enumerate(queries):
        ok = (size[t] == size[i]) & ((pattern[t] & unavailable[i]) == 0)
        if exact:
            ok &= (pattern[t] == pattern[i]) & (largest[t] == largest[i])
        bank = t[ok]
        if not len(bank):
            continue
        distance = abs(log_amount[bank] - log_amount[i]) + .3 * (home[bank] != home[i])
        order = bank[np.argsort(distance, kind='stable')]
        _, first = np.unique(groups[order], return_index=True)
        nearest = order[np.sort(first)[:DONORS]]
        support[j] = len(nearest)
        donors[j] = np.resize(nearest, DONORS)
    return donors, support


def fit(ctx, amount, missing, groups, home, y, t, q):
    assert not np.isin(groups[t], groups[q]).any()
    x = np.c_[ctx, bill_features(amount)]
    clf = tree().fit(x[t], y[t])
    actual = clf.predict(x[q], raw_score=True)
    columns = [actual]
    for exact in (False, True):
        bank, support = matches(amount, missing, groups, home, t, q, exact)
        drawn = amount[bank] / amount[bank].sum(2, keepdims=True).clip(min=1)
        drawn *= amount[q].sum(1)[:, None, None]
        valid = support >= DONORS
        np.testing.assert_allclose(drawn[valid].sum(2), np.broadcast_to(amount[q[valid]].sum(1)[:, None], drawn[valid].shape[:2]))
        assert not (drawn[valid] * missing[q[valid], None]).any()
        if exact:
            assert (drawn[valid].argmax(2) == amount[q[valid]].argmax(1)[:, None]).all()
        rx = np.c_[np.repeat(ctx[q], DONORS, axis=0), bill_features(drawn.reshape(-1, 5))]
        counter = clf.predict(rx, raw_score=True).reshape(len(q), DONORS)
        columns.extend([logit(expit(counter).mean(1).clip(.00001,.99999)), counter.min(1), counter.max(1), support])
    return np.column_stack(columns)


def decisions(raw, parent, conf):
    side = np.where(parent, -1., 1.)
    actual = raw[:, 0] * side
    loose, exact = raw[:, 1] * side, raw[:, 5] * side
    adverse_max = np.where(parent, -raw[:, 6], raw[:, 7])
    supported = (raw[:, 4] >= DONORS) & (raw[:, 8] >= DONORS)
    both = supported & (actual > 0) & (actual - loose > conf) & (actual - exact > conf)
    return dict(direct=actual > 0, identity=(raw[:, 4] >= DONORS) & (actual > 0) & (loose <= 0),
                allocation=supported & (actual > 0) & (exact <= 0),
                both_effects=both, above_all_matched=both & (actual > adverse_max + 1.e-8))


def run():
    frame, y, g, ids, folds, conf, base, masks, solo, same = data()
    n = len(y)
    reg, _, spatial, party = matrices(frame)
    missing = frame[FEES].isna().to_numpy()
    amount = frame[FEES].fillna(0).to_numpy()
    paid = amount.max(1) > 0
    personal = paid & np.isin(amount.argmax(1), [0, 3, 4])
    groups = frame.PassengerId.str[:4].to_numpy()
    home = frame.HomePlanet.fillna('?').to_numpy()
    ctx = np.c_[reg, spatial, party, missing, np.log1p(amount.sum(1))]
    core, old = repeated_objections(frame, y, ids, folds, conf, base, masks, solo, same)
    hard = test_consensus(frame, y, ids)
    OUT.mkdir(exist_ok=True)
    wrong = base['random'][:n] != y
    positive_fields = (amount > 0).sum(1)
    report = dict(method='Use the actual receipt score and average probabilities for twelve distinct training bookings '
        'with the same number of charged services and nearest log total and origin. Rescale each share vector to the '
        'queried budget and hold all manifest and peer features fixed. Compare changing service identities against '
        'preserving both the set of services and the largest service. Queries exclude their entire booking. '
        'Observed totals and positive amounts exclude missing fields.', splits={},
        personal_common_error_positive_field_counts={str(k):int((core & wrong & personal[:n] & (positive_fields[:n]==k)).sum()) for k in range(1,6)})
    for tag, fold in folds.items():
        raw = np.zeros((len(ids), 9))
        for k in range(9):
            t = np.flatnonzero((fold != k) & paid[:n])
            q = np.flatnonzero((fold == k) & paid[:n]) if k < 8 else n+np.flatnonzero(paid[n:])
            cache = OUT/(f'{tag}_{k}.npz' if k < 8 else 'test.npz')
            if not cache.exists():
                np.savez_compressed(cache, t=t, ids=ids[q], labels=y[t], scores=fit(ctx,amount,missing,groups,home,y,t,q))
            with np.load(cache) as z:
                for key, val in [('t',t),('ids',ids[q]),('labels',y[t])]:
                    np.testing.assert_array_equal(z[key], val)
                raw[q] = z['scores']
        parent = base[tag]
        rows = {}
        for name, change in decisions(raw,parent,conf).items():
            flag = paid & same[tag] & change
            scopes = dict(all=masks[tag]['all'], new_orders=masks[tag]['new_orders'], common=core,
                          unchallenged=core & ~old.any(1), personal_common=core & personal[:n])
            row = {s:count(flag[:n], m, parent[:n]!=y) for s,m in scopes.items()}
            row.update(test=int(flag[n:].sum()), hard_test=int((flag[n:] & hard).sum()))
            rows[name] = row
        report['splits'][tag] = rows
        print(tag, [(k,v['all'],v['personal_common'],v['test']) for k,v in rows.items()], flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/budget_matched_receipt_replacements_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    with threadpool_limits(2):
        run()
