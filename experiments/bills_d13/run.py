"""Price neighborhoods across whole bookings, with cross-fitted CatBoost residuals.

The price bandwidth, shrinkage, and common-price cutoff were chosen after looking
at historical validation results. Neither split is an untouched estimate.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.receipt_index_directions_d05.run import get_rows, teacher
from online_iteration_d11 import replay
from scored_category_incumbent import load as current
from scored_partner_incumbent import load

OUT = Path(__file__).with_name('prediction.npz')
FEES = 'RoomService FoodCourt ShoppingMall Spa VRDeck'.split()


def neighborhood(ids):
    d = pd.concat([pd.read_csv(ROOT / f'data/official/{p}.csv',
                               usecols=['PassengerId', 'HomePlanet', 'Destination', 'Cabin', *FEES])
                   for p in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(ids, d.PassengerId)
    group = d.PassengerId.str[:4]
    deck = d.Cabin.str[:1]
    home = d.HomePlanet.fillna(d.groupby(group).HomePlanet.transform('first'))
    home = home.fillna(deck.map({'G': 'Earth', 'A': 'Europa', 'B': 'Europa',
                                'C': 'Europa', 'T': 'Europa'})).fillna('?')
    count = d[FEES].gt(0).sum(axis=1)
    price = (d[FEES].sum(axis=1) + .5 * count).to_numpy()
    rows = np.flatnonzero(count > 0)
    x = np.c_[price[rows] / 8, pd.get_dummies(home.iloc[rows]).to_numpy(float)]
    i, j = rows[cKDTree(x).query_pairs(1., output_type='ndarray')].T
    group = group.to_numpy()
    cross = group[i] != group[j]
    i, j = i[cross], j[cross]
    np.testing.assert_array_equal(home.to_numpy()[i], home.to_numpy()[j])
    deck = deck.fillna('?').to_numpy()
    dest = d.Destination.fillna('?').to_numpy()
    confidence = np.where(d[FEES].notna().all(axis=1), 1., .65)
    w = np.exp(-.5 * ((price[i] - price[j]) / 1.3)**2) * confidence[i] * confidence[j]
    w *= (.08 + .92 * (deck[i] == deck[j])) * (.10 + .90 * (dest[i] == dest[j]))
    i, j, w = np.r_[i, j], np.r_[j, i], np.tile(w, 2)
    # Density uses all observed attributes, including the unlabelled test roster.
    mass = np.bincount(i, weights=w, minlength=len(ids))
    return group, i, j, w, mass


def predict(tag, ids, y, graph):
    group, i, j, weights, mass = graph
    t, q = get_rows(tag)
    assert not np.isin(group[t], group[q]).any()
    assert np.all(t < len(y))
    # Only use the donor scores from the three booking-held inner fits.
    p = teacher(tag, ids, t, q)[0][:len(t)]
    donor, ask = np.full(len(ids), -1, int), np.full(len(ids), -1, int)
    donor[t], ask[q] = np.arange(len(t)), np.arange(len(q))
    keep = (ask[i] >= 0) & (donor[j] >= 0)
    a, b, w = ask[i[keep]], donor[j[keep]], weights[keep]
    score = np.bincount(a, weights=w * (y[t[b]] - p[b]), minlength=len(q))
    hessian = np.bincount(a, weights=w * (p[b] * (1 - p[b])), minlength=len(q))
    raw = score / (1.5 + hessian)
    # Common fare bands contain heterogeneous households. Retain the original
    # model where the sum of weights exceeds 24 equivalent passengers.
    return q, raw * (mass[q] <= 24.), raw


def compare(y, base, delta, mask, folds):
    sel = np.flatnonzero(mask)
    y, p, x = y[sel], base[sel], delta[sel]
    after = expit(logit(p) + x)
    prev, fresh = (p >= .5) == y, (after >= .5) == y
    gain = np.sum(np.log(np.where(y, after, 1 - after) / np.where(y, p, 1 - p)))
    net = np.bincount(folds[sel], weights=fresh.astype(int) - prev).astype(int)
    return dict(n=len(y), correct=int(fresh.sum()), fixes=int((~prev & fresh).sum()),
                harms=int((prev & ~fresh).sum()), net_by_fold=net.tolist(),
                mean_logloss_gain=float(gain / len(y)))


def main():
    ids, y, actual, available, _ = current()
    n = len(y)
    graph = neighborhood(ids)
    q, delta, raw = predict('full', ids, y, graph)
    np.testing.assert_array_equal(q, np.arange(n, len(ids)))
    packet = dict(ids=ids[q], parent=actual[q], delta=delta, raw=raw,
                  recipe='increment', old=np.full(len(q), .5), new=expit(delta), weight=1.)
    for prefix in ['fold', 'alt']:
        ii, yy, base, mask, _ = load(alternate=prefix == 'alt')
        np.testing.assert_array_equal(ii, ids)
        np.testing.assert_array_equal(yy, y)
        held, uncut = np.full((2, n), np.nan)
        folds = np.full(n, -1)
        for k in range(5):
            rows, corrected, all_prices = predict(prefix + str(k), ids, y, graph)
            assert np.all(folds[rows] == -1)
            held[rows], uncut[rows], folds[rows] = corrected, all_prices, k
        np.testing.assert_array_equal(folds >= 0, mask)
        packet[prefix + '_delta'] = held
        packet[prefix + '_raw'] = uncut
        print(prefix, compare(y, base, held, mask, folds), flush=True)
        print(prefix, 'uncut', compare(y, base, uncut, mask, folds), flush=True)
        if prefix == 'fold':
            print('current holdout', compare(y, actual, held, available, folds), flush=True)
    np.savez_compressed(OUT, **packet)
    with np.load(OUT) as z:
        restored = replay(z)
        np.testing.assert_allclose(restored, expit(logit(actual[q]) + delta), atol=1e-7)
        np.testing.assert_array_equal(restored >= .5, logit(actual[q]) + delta >= 0)
    print('Test changes', int(np.sum((restored >= .5) != (actual[q] >= .5))),
          'uncut', int(np.sum((logit(actual[q]) + raw >= 0) != (actual[q] >= .5))))


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
