"""Learn an outcome-free behavioral representation by recognizing actual traveling companions."""
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from paired_view_interactions_n28 import matrices
from tied_cabin_age_releases_n29 import data

OUT = ART / 'nov29_learned_travel_companions'


def person(frame):
    cab = frame.Cabin.str.split('/', expand=True)
    cats = [frame[col] for col in ['HomePlanet', 'CryoSleep', 'Destination', 'VIP']] + [cab[0], cab[2]]
    cat = np.column_stack([pd.factorize(col, sort=True)[0] for col in cats])
    fees = frame[FEES]
    obs = np.c_[frame.Age.fillna(-5) / 35, np.log1p(fees.fillna(0)) / 5,
                fees.isna(), frame.Age.isna()]
    return cat, obs


def pairs(cat, obs, left, right):
    a, b = obs[left], obs[right]
    return np.c_[cat[left] == cat[right], cat[left] < 0, cat[right] < 0, a, b, abs(a - b)]


def examples(groups, cat, bank, rng):
    bookings = pd.Series(bank).groupby(groups[bank])
    true = np.asarray([pair for _, rows in bookings for pair in itertools.permutations(rows, 2)])
    a, b = true.T
    # Match the replacement to the actual companion on home planet and deck. This
    # prevents the auxiliary classifier from succeeding through those fields alone.
    pools = {}
    for idx in bank:
        pools.setdefault(tuple(cat[idx, [0, 4]]), []).append(idx)
    pools = {k: np.asarray(v) for k, v in pools.items()}
    fake = np.empty(len(a), int)
    good = np.ones(len(a), bool)
    for j, (left, right) in enumerate(true):
        pool = pools[tuple(cat[right, [0, 4]])]
        choices = pool[groups[pool] != groups[left]]
        if len(choices):
            fake[j] = rng.choice(choices)
        else:
            good[j] = False
    return a[good], b[good], fake[good]


def representation(cat, obs, groups, bank, query, top, rng):
    left, right, fake = examples(groups, cat, bank, rng)
    x = pairs(cat, obs, np.tile(left, 2), np.r_[right, fake])
    n = len(right)
    true = np.arange(2 * n) < n
    # Each anchor still has one positive and one negative example after randomization.
    swap = rng.random(n) < .5
    labels = [true, np.r_[swap, ~swap]]
    keys = np.column_stack([cat[bank, 0], cat[bank, 1], top[bank]])
    anchors = []
    for key in np.unique(keys, axis=0):
        pool = bank[(keys == key).all(1)]
        if len(pool) >= 30:
            anchors.append(rng.choice(pool))
    parts = []
    for label in labels:
        model = tree().set_params(n_estimators=70, min_child_samples=30, num_leaves=9)
        model.fit(x, label)
        parts.append(np.column_stack([model.predict(pairs(cat, obs, query, anchor + np.zeros_like(query)),
                                                    raw_score=True) for anchor in anchors]))
    return parts


def fit(x, cat, obs, groups, top, y, t, q):
    estimates = []
    for bank, readout in GroupKFold(2, shuffle=True, random_state=30903).split(t, groups=groups[t]):
        a, r = t[bank], t[readout]
        assert not np.isin(groups[a], groups[np.r_[r, q]]).any()
        assert not np.isin(groups[r], groups[q]).any()
        sample = np.r_[r, q]
        real, sham = representation(cat, obs, groups, a, sample, top, np.random.default_rng(30913))
        preds = []
        for design in [x[sample], np.c_[x[sample], real], np.c_[x[sample], sham], real]:
            model = tree().fit(design[:len(r)], y[r])
            preds.append(model.predict(design[len(r):], raw_score=True))
        estimates.append(np.column_stack(preds))
    return np.stack(estimates, axis=1)


def run():
    frame, y, g, ids, folds, conf, parents, masks, solo, same = data()
    n = len(y)
    x = np.column_stack(matrices(frame))
    groups = frame.PassengerId.str[:4].to_numpy()
    cat, obs = person(frame)
    amount = frame[FEES].fillna(0).to_numpy()
    top = np.where(amount.max(1) > 0, amount.argmax(1), -1)
    OUT.mkdir(exist_ok=True)
    report = dict(method='Learn to recognize true companions against replacement companions matched on home planet and deck. Encode each passenger by compatibility with common manifest profiles. The auxiliary training orders, outcome training orders, and outer evaluation orders are mutually disjoint. Repeat with swapped roles and with within-pair randomized training targets. Passenger names, order identifiers and cabin numbers are excluded from the companion classifier.', splits={})
    for tag, f in folds.items():
        raw = np.empty((len(ids), 2, 4))
        for k in range(9):
            t = np.flatnonzero(f != k)
            q = np.flatnonzero(f == k) if k < 8 else np.arange(n, len(ids))
            path = OUT / (f'{tag}_{k}.npz' if k < 8 else 'test.npz')
            if not path.exists():
                scores = fit(x, cat, obs, groups, top, y, t, q)
                np.savez_compressed(path, t=t, q=q, labels=y[t], ids=ids[q], scores=scores)
            with np.load(path) as z:
                for key, value in [('t', t), ('q', q), ('labels', y[t]), ('ids', ids[q])]:
                    np.testing.assert_array_equal(z[key], value)
                raw[q] = z['scores']
            print(tag, k, flush=True)
        b = parents[tag]
        signed = raw * np.where(b, -1., 1.)[:, None, None]
        original, real, sham, only = signed.mean(1).T
        rules = dict(all=real > 0, newly_correctable=(original <= 0) & (real > 0),
                     beyond_sham=(real > 0) & (original <= 0) & (sham <= 0),
                     replicated=(signed[:, :, 1] > 0).all(1) & (sham <= 0) & (original <= 0),
                     supported_by_profile=(real > 0) & (only > 0) & (original <= 0) & (sham <= 0))
        rows = {}
        for key, use in rules.items():
            flag = use & same[tag]
            scopes = dict(masks[tag], no_positive=masks[tag]['hard'] & (top[:n] == -1),
                          underserved=masks[tag]['hard'] & np.isin(top[:n], [0, 3, 4]))
            rows[key] = {s: count(flag[:n], m, b[:n] != y) for s, m in scopes.items()}
            rows[key]['test_changes'] = int(flag[n:].sum())
        report['splits'][tag] = rows
        print(tag, [(k,v['all'],v['hard'],v['test_changes']) for k,v in rows.items()], flush=True)
    (ROOT / 'reports/nov23_matched_learning_curve/learned_travel_companions.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    with threadpool_limits(2):
        run()
