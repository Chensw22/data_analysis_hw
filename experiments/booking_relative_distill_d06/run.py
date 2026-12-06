"""Transfer within-booking soft odds between two disjoint banks of query orders."""
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import brentq
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.frozen_export_inventory_d06.audit import decisions, inventory
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256, validate_submission
from scored_partner_incumbent import load

OUT = ROOT / 'artifacts/booking_relative_distill_d06'
REPORT = ROOT / 'reports/booking_relative_distill_d06'
PROTOCOL = REPORT / 'protocol.json'
ARMS = ['self', 'real', 'sham']
CATEGORIES = ['HomePlanet', 'Destination', 'Deck', 'Side', 'CryoSleep', 'VIP']
BILLS = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 'TotalPaid']


def write(name, data):
    (REPORT / (name + '.json')).write_text(json.dumps(data, indent=2) + '\n')


def basis(frame, t):
    raw = frame.drop(columns=CATEGORIES).copy()
    raw[BILLS] = np.log1p(raw[BILLS])
    values = raw.to_numpy(float)
    missing = ~np.isfinite(values)
    values = np.where(missing, np.nanmedian(values[t], axis=0), values)
    low, mid, high = np.quantile(values[t], [.25, .5, .75], axis=0)
    std = (high - low).clip(.25)
    numeric = ((values - mid) / std).clip(-5, 5)
    cats = []
    for name in CATEGORIES:
        col = frame[name].fillna('MISSING').to_numpy(dtype=str)
        levels = np.union1d(col[t], ['MISSING'])
        cats.append(col[:, None] == levels)
    raw_design = np.column_stack([numeric, missing, *cats])
    knots = np.quantile(numeric[t], [.25, .5, .75], axis=0)
    rng = np.random.default_rng(78319)
    freq = rng.normal(size=(raw_design.shape[1], 64)) / np.sqrt(raw_design.shape[1])
    phase = rng.uniform(0, 2*np.pi, 64)
    return np.column_stack([raw_design, *[(numeric - k).clip(0) for k in knots],
                            np.cos(raw_design @ freq + phase)])


def complete(rows, group, sizes):
    by_order = defaultdict(list)
    for row in rows:
        by_order[group[row]].append(row)
    return {g: np.sort(v) for g, v in by_order.items() if len(v) == sizes[g] and len(v) > 1}


def edges(orders, observed=None):
    first, second, weights = [], [], []
    for members in orders.values():
        pairs = list(combinations(members, 2))
        if observed is not None:
            pairs = [(a, b) for a, b in pairs if observed[a] != observed[b]]
        for a, b in pairs:
            first.append(a)
            second.append(b)
            weights.append(1 / len(pairs))
    return np.asarray(first, int), np.asarray(second, int), np.asarray(weights)


def bank_assignment(orders, size):
    role = np.full(size, -1, int)
    rng = np.random.default_rng(78320)
    for k in sorted({len(v) for v in orders.values()}):
        bookings = np.array(sorted(g for g, v in orders.items() if len(v) == k))
        for i, g in enumerate(rng.permutation(bookings)):
            role[orders[g]] = i % 2
    return role


def shuffle_orders(orders, donor, recipient_bank):
    lookup = np.arange(len(donor))
    rng = np.random.default_rng(78321 + recipient_bank)
    for k in sorted({len(v) for v in orders.values()}):
        keys = rng.permutation(sorted(g for g, v in orders.items() if len(v) == k))
        for aa, bb in zip(keys, np.roll(keys, 1), strict=True):
            lookup[orders[aa]] = orders[bb]
    used = np.concatenate(list(orders.values()))
    np.testing.assert_array_equal(np.sort(lookup[used]), np.sort(used))
    return lookup


def fit(difference, target, w, start):
    # D contains an item feature difference. Ridge makes each Newton system PD.
    beta = start.copy()
    def loss(b):
        z = difference @ b
        return w @ (np.logaddexp(0, z) - target*z) + 4*np.dot(b, b)
    for _ in range(40):
        p = expit(difference @ beta)
        grad = difference.T @ (w * (p-target)) + 8*beta
        if np.max(abs(grad)) < 5e-8:
            break
        h = difference.T @ ((w*p*(1-p))[:, None]*difference)
        h.flat[::len(beta)+1] += 8
        step = solve(h, grad, assume_a='pos')
        a = 1.
        while loss(beta - a*step) > loss(beta) + 1e-11:
            a *= .5
            assert a > 1e-8
        beta -= a*step
    else:
        raise RuntimeError('Newton solve did not converge')
    return beta


def project(parent, change, orders):
    out = parent.copy()
    max_error = 0.
    for members in orders.values():
        p, adj = parent[members], .25 * change[members]
        z = logit(p) + adj
        if np.ptp(adj) == 0:
            continue
        # Widen the mathematical bracket to tolerate rounding at zero spread.
        intercept = brentq(lambda u: expit(z + u).sum() - p.sum(),
                           -adj.max()-1e-9, -adj.min()+1e-9, xtol=5e-15)
        out[members] = expit(z + intercept)
        max_error = max(max_error, abs(out[members].sum()-p.sum()))
    assert max_error < 1e-11
    return out, max_error


def train(tag, frame, ids, groups, t, q, train_labels, query_parent):
    assert len(np.intersect1d(groups[t], groups[q])) == 0 and len(query_parent) == len(q)
    assert np.all((query_parent > 0) & (query_parent < 1))
    size = len(ids)
    counts = np.bincount(groups)
    train_orders, ask_orders = (complete(z, groups, counts) for z in (t, q))
    truth = np.full(size, -1, int)
    truth[t] = train_labels
    a, b, w = edges(train_orders, truth)
    assert np.all(np.isin(np.r_[a, b], t))
    phi = basis(frame, t)
    hard = phi[a] - phi[b]
    y = truth[a].astype(float)
    beta = fit(hard, y, w, np.zeros(phi.shape[1]))
    base = phi @ beta
    parent = np.full(size, np.nan)
    parent[q] = query_parent
    role = bank_assignment(ask_orders, size)
    utility = np.tile(base, (3, 1))
    proof = []
    for recipient in (0, 1):
        recv = np.flatnonzero(role == recipient)
        orders = {g: v for g, v in ask_orders.items() if role[v[0]] == 1-recipient}
        donor = np.concatenate(list(orders.values()))
        assert not np.isin(groups[recv], groups[donor]).any()
        assert set(np.r_[recv, donor]) == set(np.flatnonzero(role >= 0))
        u, v, masses = edges(orders)
        perm = shuffle_orders(orders, role, recipient)
        assert np.isin(np.r_[u, v, perm[u], perm[v]], donor).all()
        source = np.stack([base, logit(parent), logit(parent[perm])])
        targets = expit(source[:, u] - source[:, v])
        np.testing.assert_allclose(targets[1], parent[u]*(1-parent[v]) /
                                   (parent[u]*(1-parent[v])+parent[v]*(1-parent[u])), atol=4e-15, rtol=0)
        np.testing.assert_allclose(np.sort(targets[1]), np.sort(targets[2]), atol=1e-14, rtol=0)
        combined = np.vstack([hard, phi[u]-phi[v]])
        weight = np.r_[w, .5*w.sum()*masses/masses.sum()]
        for j in range(3):
            fitted = fit(combined, np.r_[y, targets[j]], weight, beta)
            utility[j, recv] = phi[recv] @ fitted
        proof.append(dict(recipient_rows=len(recv), donor_rows=len(donor), donor_orders=len(orders),
                          source_pairs=len(u), donor_orders_reassigned=sum(int(perm[m[0]]!=m[0]) for m in orders.values()),
                          mean_abs_soft_target_difference=float(abs(targets[1]-targets[2]).mean())))
    delta = utility[0,q] - base[q]
    assert np.max(abs(delta)) < 1e-7
    forecasts, errors = zip(*(project(parent, u-utility[0], ask_orders) for u in utility))
    p = np.stack(forecasts)[:, q]
    np.testing.assert_array_equal(p[0], parent[q])
    np.testing.assert_array_equal(p[:,role[q]<0], np.tile(query_parent[role[q]<0],(3,1)))
    src = OUT / (tag + '.npz')
    np.savez_compressed(src, ids=ids[q], q=q, t=t, source='59446939', protocol=sha256(PROTOCOL),
                        arms=ARMS, bank=role[q], parent=parent[q], base=base[q], utility=utility[:,q], p=p)
    return dict(packet_sha256=sha256(src), rows=len(q), eligible_rows=int((role[q]>=0).sum()),
                eligible_orders=len(ask_orders), training_rows=len(t), mixed_training_orders=int(np.rint(w.sum())),
                observed_pairs=len(w), max_count_error=float(max(errors)), self_stationary_error=float(np.max(abs(delta))),
                banks=proof)


def freeze(ids, q):
    with np.load(OUT/'full.npz') as z:
        out, parent = z['p'][1], z['parent']
        np.testing.assert_array_equal(z['ids'], ids[q])
    file = OUT/'full_replay.csv'
    pd.DataFrame(dict(PassengerId=ids[q], Transported=out>=.5)).to_csv(file, index=False)
    valid = validate_submission(file, ROOT/'data/official/test.csv')
    np.testing.assert_array_equal(decisions(file, ids[q]), out>=.5)
    key = hashlib.sha256((out>=.5).astype(np.uint8).tobytes()).hexdigest()
    cutoff = datetime.now(timezone.utc)
    coverage, official = inventory(ids[q], cutoff)
    local = []
    files = sorted((ROOT/'artifacts').glob('proposal_*/submission.csv'))
    for f in files:
        if np.array_equal(decisions(f,ids[q]), out>=.5):
            local.append(f.parent.name)
    return dict(file=valid, frozen_utc=cutoff.isoformat(), vector_sha256=key,
                changes=int(np.count_nonzero((out>=.5)!=(parent>=.5))), official_matches=official.get(key,[]),
                receipts_checked=coverage['complete_local_receipts'], distinct_receipt_vectors=len(official),
                local_matches=local, local_exports_checked=len(files))


def run():
    frame, y, groups, ids = load_manifest()
    # All banks and permutations preserve order by the numeric member suffix within each booking.
    assert all(list(ids[np.flatnonzero(groups==g)]) == sorted(ids[groups==g]) for g in np.unique(groups))
    for prefix in ['fold', 'alt']:
        roster, labels, p, _, _ = load(alternate=prefix=='alt')
        np.testing.assert_array_equal(ids,roster)
        np.testing.assert_array_equal(y,labels)
        tags = (['full'] if prefix=='fold' else []) + [prefix+str(i) for i in range(5)]
        for tag in tags:
            t,q = get_rows(tag)
            record = train(tag,frame,ids,groups,t,q,y[t],p[q])
            if tag=='full':
                record.update(freeze(ids,q))
            write(tag, record)
            print(tag, 'eligible', record['eligible_rows'], 'packet',record['packet_sha256'][:12],flush=True)
    from experiments.booking_relative_distill_d06.evaluate import review
    review()


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
