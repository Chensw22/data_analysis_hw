"""Integrate class-conditional passenger likelihood over all dependence trees."""
import json

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from four_tied_releases_n30 import data
from locate_unrecovered_passengers_n30 import inventory
from receipt_conditioned_manifest_trees_n30 import design
from route_consensus_age_receipt_n30 import membership


OUT = ART / 'nov30_average_manifest_dependence_trees'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/average_manifest_dependence_trees_n30.json'


def fields(frame):
    manifest = design(frame)[0]
    amounts = frame[FEES].to_numpy()
    # A missing charge remains distinct from a recorded zero.
    fees = np.where(np.isfinite(amounts), np.digitize(amounts, [1, 200, 800, 1800]) + 1, 0)
    cabin = pd.to_numeric(frame.Cabin.str.split('/').str[1], errors='coerce').to_numpy()
    block = np.where(np.isfinite(cabin), np.digitize(cabin, np.arange(150, 1900, 150)) + 1, 0)
    return np.column_stack([manifest, fees, block])


def tree_mass(edges):
    # Any principal cofactor of the weighted Laplacian sums all tree products.
    lap = -edges.copy()
    j = np.arange(edges.shape[-1])
    lap[..., j, j] = edges.sum(axis=-1)
    sign, logmass = np.linalg.slogdet(lap[..., :-1, :-1])
    assert (sign > 0).all()
    return logmass


def estimate(x, sizes):
    d = x.shape[1]
    info = np.zeros((d, d))
    ratios = {}
    # Coherent smoothed pair tables: both marginals arise from the same prior mass
    # (one total pseudo-passenger, uniform in each field).
    marginal = [(np.bincount(x[:, j], minlength=s) + 1 / s) / (len(x) + 1)
                for j, s in enumerate(sizes)]
    for i in range(d):
        for j in range(i):
            si, sj = sizes[i], sizes[j]
            cnt = np.bincount(x[:, i] * sj + x[:, j], minlength=si*sj).reshape(si, sj)
            raw = (cnt + 1 / (si*sj)) / (len(x) + 1)
            independent = marginal[i][:, None] * marginal[j]
            pair = ((len(x) + 1) * raw + 48 * independent) / (len(x) + 49)
            lift = pair / independent
            ratios[i, j] = lift
            info[i, j] = info[j, i] = np.sum(pair * np.log(lift))
    return marginal, ratios, info


def likelihood(x, marginal, ratios, prior):
    independent = sum(np.log(prob[x[:, j]]) for j, prob in enumerate(marginal))
    norm = tree_mass(prior)
    tree = minimum_spanning_tree(-prior).tocoo()
    best = independent.copy()
    averaged = independent.copy()
    tree_edges = {tuple(sorted(pair, reverse=True)) for pair in zip(tree.row, tree.col)}
    for start in range(0, len(x), 160):
        rows = slice(start, start+160)
        batch = x[rows]
        weighted = np.broadcast_to(prior, (len(batch), *prior.shape)).copy()
        for (i, j), table in ratios.items():
            lift = table[batch[:, i], batch[:, j]]
            weighted[:, i, j] *= lift
            weighted[:, j, i] *= lift
            if (i, j) in tree_edges:
                best[rows] += np.log(lift)
        averaged[rows] += tree_mass(weighted) - norm
    return np.column_stack([independent, best, averaged])


def fit(x, sizes, y, train, query):
    estimates = [estimate(x[train[y[train] == label]], sizes) for label in (False, True)]
    prevalence = y[train].mean()
    info = (1 - prevalence) * estimates[0][2] + prevalence * estimates[1][2]
    prior = np.exp(6 * info)
    np.fill_diagonal(prior, 0)
    a, b = [likelihood(x[query], marginal, ratios, prior) for marginal, ratios, _ in estimates]
    return b - a + np.log(prevalence / (1 - prevalence))


def run():
    frame, y, _, ids, folds, confidence, base, masks, _, same = data()
    n = len(y)
    group = frame.PassengerId.str[:4].to_numpy()
    x = fields(frame)
    sizes = x.max(axis=0) + 1
    b = base['random']
    eligible = same['random'] & same['ordered'] & (b == base['ordered'])
    silent, recovered = inventory(frame, y, ids, folds, confidence, base)
    persistent = silent & ~recovered & eligible[:n]
    paid = frame[FEES].gt(0).any(axis=1).to_numpy()
    slices = dict(all=masks['random']['all'], fresh=masks['random']['new_orders'],
                  persistent=persistent, zero_positive=persistent & ~paid[:n] & b[:n],
                  paid_negative=persistent & paid[:n] & ~b[:n])
    seed = 30617
    extra = np.empty(n, int)
    for k, (_, h) in enumerate(GroupKFold(8, shuffle=True, random_state=seed).split(x[:n], groups=group[:n])):
        extra[h] = k
    OUT.mkdir(exist_ok=True)
    votes = {}
    for tag, fold in dict(**folds, **{str(seed): extra}).items():
        test_fold = membership(group[n:], tag, group[:n], fold)
        raw = np.full((len(ids), 3), np.nan)
        for k in range(8):
            t = np.flatnonzero(fold != k)
            q = np.r_[np.flatnonzero(fold == k), n+np.flatnonzero(test_fold == k)]
            assert not np.isin(group[t], group[q]).any()
            raw[q] = fit(x, sizes, y, t, q)
        assert np.isfinite(raw).all()
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, fold=fold, raw=raw)
        independent, best, avg = (raw * np.where(b, -1., 1.)[:, None]).T
        votes[tag] = dict(average=eligible & (avg > 0), best=eligible & (best > 0),
                          average_only=eligible & (avg > 0) & (best <= 0),
                          beyond_independence=eligible & (avg > 0) & (independent <= 0),
                          beyond_both=eligible & (avg > 0) & (np.maximum(best, independent) <= 0),
                          replaces_best=eligible & (avg > 0) & (avg - best > confidence))
    votes['majority'] = {k:np.stack([v[k] for v in votes.values()]).sum(0) >= 2 for k in votes['random']}
    def measure(flag):
        return dict(**{s:count(flag[:n], m, y != b[:n]) for s, m in slices.items()},
                    test=int(flag[n:].sum()))
    report = {tag:{key:measure(v) for key, v in bank.items()} for tag, bank in votes.items()}
    report['method'] = ('Compare independent class-conditional categorical fields, a maximum-weight dependency tree, '
                        'and the exact mixture over every spanning tree of the same fourteen registration, cabin and '
                        'service fields. Each component is probabilistically normalized; the pooled prior over structures '
                        'is shared by both classes. All fitting for each training and test query excludes its booking.')
    REPORT.write_text(json.dumps(report, indent=2)+'\n')
    print(report['majority'], flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
