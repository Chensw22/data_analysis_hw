"""Compare observed largest-charge probabilities with maxima implied by independent services."""
import json

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, data, tree
from paired_view_interactions_n28 import matrices


def bin_probabilities(x, observed, train, query, y, bins):
    results = []
    # Separate conditional distributions permit different covariate effects for
    # transported and non-transported passengers.
    for outcome in [False, True]:
        rows = train[y[train] == outcome]
        clf = LogisticRegression(C=.13, max_iter=350).fit(x[rows], observed[rows])
        p = np.zeros((len(query), bins))
        p[:, clf.classes_] = clf.predict_proba(x[query])
        results.append(p)
    return np.stack(results)


def predict(x, fees, y, train, query, cuts):
    normalizer = StandardScaler().fit(x[train])
    scaled = normalizer.transform(x).clip(-6, 6)
    categories = np.digitize(fees, cuts, right=True)
    peak = categories.max(axis=1)
    bins = len(cuts) + 1
    joint = bin_probabilities(scaled, peak, train, query, y, bins)
    cumulative = np.ones_like(joint)
    for service in categories.T:
        marginal = bin_probabilities(scaled, service, train, query, y, bins)
        cumulative *= np.cumsum(marginal, axis=-1)
    independent = np.diff(cumulative, axis=-1, prepend=0.)
    def ratio(density):
        mass = density[:, np.arange(len(query)), peak[query]].clip(1e-7, 1.)
        return np.log(mass[1]) - np.log(mass[0])
    return np.column_stack([ratio(independent), ratio(joint)])


def run():
    frame, y, groups, ids, folds, confidence, base, masks, solo = data()
    n = len(y)
    reg, _, berth, party = matrices(frame)
    charges = frame[FEES]
    # Measure the maximum among reported amounts, retaining missingness as a
    # covariate for both the marginal and joint distribution.
    x = np.c_[reg, berth, party[:, :2], charges.isna()]
    fees = charges.fillna(0).to_numpy()
    has_charge = fees.max(axis=1) > 0
    grids = [[0, 25, 100, 400, 1000, 2500], [0, 50, 200, 600, 1500, 4000]]
    cache, report = {}, {}
    for mode, fold in folds.items():
        scores = np.zeros((len(ids), 5))
        for k in range(9):
            t = np.flatnonzero(fold != k)
            q = np.flatnonzero(fold == k) if k < 8 else np.arange(n, len(ids))
            assert not np.isin(groups[t], frame.PassengerId.iloc[q].str[:4]).any()
            if k == 8 and mode == 'ordered':
                scores[q] = cache['random'][q]
                continue
            prior = tree().fit(x[t], y[t]).predict(x[q], raw_score=True)
            scores[q] = np.column_stack([prior, *[predict(x, fees, y, t, q, grid) for grid in grids]])
        assert np.isfinite(scores).all()
        prior, ind1, joint1, ind2, joint2 = scores.T
        parent = base[mode]
        margin = np.where(parent, 1., -1.) * confidence
        flag = (prior + joint1 >= 0) != parent
        flag &= (prior + joint2 >= 0) != parent
        flag &= (margin + (joint1 + joint2 - ind1 - ind2) / 2 >= 0) != parent
        row = {}
        for scope, take in [('all', flag), ('paying', flag & has_charge), ('no_observed_charge', flag & ~has_charge)]:
            wrong = parent[:n] != y
            row[scope] = {s: count(take[:n], m, wrong) for s, m in masks[mode].items()}
            row[scope]['test'] = int(take[n:].sum())
        cache[mode] = scores
        report[mode] = row
        print(mode, [(scope, row[scope]['all']) for scope in row], flush=True)
    dest = ART / 'nov29_maximum_charge_likelihood'
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest / 'aligned.npz', ids=ids, y=y, **cache)
    (ROOT / 'reports/nov23_matched_learning_curve/maximum_charge_likelihood.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    with threadpool_limits(2):
        run()
