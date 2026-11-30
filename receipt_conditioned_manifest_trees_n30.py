"""Learn which manifest fields depend on one another among passengers with comparable receipts."""
from itertools import combinations
import json

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order
from sklearn.metrics import mutual_info_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from audit_shared_failure_directions_n29 import test_consensus
from remaining_shared_misses_after_panels_n29 import repeated_objections
from three_tied_releases_n30 import data


def design(f):
    fees = f[FEES].fillna(0).to_numpy()
    peak = fees.max(axis=1)
    domain = np.where(peak > 0, 1 + fees.argmax(axis=1), 0)
    band = np.digitize(peak, [500, 1500])
    cabin = f.Cabin.str.split('/', expand=True)
    order = f.PassengerId.str[:4]
    values = pd.DataFrame(dict(origin=f.HomePlanet, destination=f.Destination,
        sleep=f.CryoSleep, vip=f.VIP, deck=cabin[0], side=cabin[2],
        age=pd.cut(f.Age, [-1, 12, 18, 29, 49, 120]), size=order.map(order.value_counts()).clip(upper=4)))
    codes = np.column_stack([pd.factorize(values[c].astype('string').fillna('?'), sort=True)[0] for c in values])
    return codes, domain, domain * 3 + band


def structure(rows, fields):
    x = fields[rows]
    weights = np.zeros((x.shape[1], x.shape[1]))
    for a, b in combinations(range(x.shape[1]), 2):
        weights[a, b] = 1 + mutual_info_score(x[:, a], x[:, b])
    edges = minimum_spanning_tree(-weights)
    order, parents = breadth_first_order(edges, 0, directed=False)
    return [(parents[v], v) for v in order[1:]]


def likelihood(fields, sizes, bank, local, queries, edges):
    # Smooth each marginal using all training donors of this outcome. A local
    # parent-child table backs off to the local child marginal when support is small.
    priors = []
    for j, size in enumerate(sizes):
        overall = (np.bincount(fields[bank, j], minlength=size) + 1) / (len(bank) + size)
        local_counts = np.bincount(fields[local, j], minlength=size)
        priors.append((local_counts + 16 * overall) / (len(local) + 16))
    marginal = sum(np.log(p[fields[queries, j]]) for j, p in enumerate(priors))
    ans = [marginal]
    for tree in edges:
        lp = marginal.copy()
        for a, b in tree:
            counts = np.bincount(fields[local, a] * sizes[b] + fields[local, b],
                                 minlength=sizes[a] * sizes[b]).reshape(sizes[a], sizes[b])
            parent, child = fields[queries, a], fields[queries, b]
            conditional = (counts[parent, child] + 16 * priors[b][child]) / (counts[parent].sum(1) + 16)
            lp += np.log(conditional / priors[b][child])
        ans.append(lp)
    return np.stack(ans, axis=1)


def fit(fields, domain, cell, y, groups, train, query):
    assert not np.isin(groups[train], groups[query]).any()
    sizes = fields.max(axis=0) + 1
    results = []
    for a, b in GroupKFold(2, shuffle=True, random_state=30197).split(train, groups=groups[train]):
        growth, donors = train[a], train[b]
        assert not np.isin(groups[growth], groups[donors]).any()
        odds = np.zeros((len(query), 3))
        for d in np.unique(domain[query]):
            learn = growth[domain[growth] == d]
            shared = structure(learn, fields)
            for label in (False, True):
                bank = donors[y[donors] == label]
                separate = structure(learn[y[learn] == label], fields)
                for c in np.unique(cell[query][domain[query] == d]):
                    local = bank[cell[bank] == c]
                    take = np.flatnonzero(cell[query] == c)
                    val = likelihood(fields, sizes, bank, local, query[take], [shared, separate])
                    odds[take] += (1 if label else -1) * (val + np.log(len(local) + 1))
        results.append(odds)
    return np.stack(results, axis=1)


def decisions(raw, parent, conf):
    signed = raw * np.where(parent, -1., 1.)[:, None, None]
    independent, shared, separate = signed.mean(axis=1).T
    both = (shared > 0) & (separate > 0)
    stable = (signed[:, :, 1:] > 0).all(axis=(1, 2))
    move = np.minimum(shared, separate) - independent
    return dict(shared=shared > 0, separate=separate > 0, consensus=both,
                incremental=both & (independent <= 0), repeated=stable & (move > conf),
                class_structure=(separate > 0) & (shared <= 0) & (separate - shared > conf))


def run():
    f, y, g, ids, folds, conf, base, masks, _, same = data()
    n = len(y)
    fields, domain, cell = design(f)
    groups = f.PassengerId.str[:4].to_numpy()
    solo = pd.Series(groups).map(pd.Series(groups).value_counts()).eq(1).to_numpy()
    core, repeated = repeated_objections(f, y, ids, folds, conf, base, masks, solo, same)
    hard_test = test_consensus(f, y, ids) & same['random'][n:]
    out = ART / 'nov30_receipt_conditioned_manifest_trees'
    out.mkdir(exist_ok=True)
    report = {}
    for tag, fold in folds.items():
        scores = np.empty((len(ids), 2, 3))
        for k in range(9):
            t = np.flatnonzero(fold != k)
            q = np.flatnonzero(fold == k) if k < 8 else np.arange(n, len(ids))
            path = out / (f'{tag}_{k}.npz' if k < 8 else 'test.npz')
            if not path.exists():
                np.savez_compressed(path, t=t, ids=ids[q], y=y[t], scores=fit(fields, domain, cell, y, groups, t, q))
            with np.load(path) as z:
                for key, val in [('t', t), ('ids', ids[q]), ('y', y[t])]:
                    np.testing.assert_array_equal(z[key], val)
                scores[q] = z['scores']
        assert np.isfinite(scores).all()
        parent = base[tag]
        wrong = parent[:n] != y
        rows = {}
        for key, choice in decisions(scores, parent, conf).items():
            flag = choice & same[tag]
            zone = dict(all=masks[tag]['all'], historic_consensus=core, unchallenged=core & ~repeated.any(1),
                        new_orders=masks[tag]['new_orders'])
            rows[key] = {s:count(flag[:n], m, wrong) for s, m in zone.items()}
            rows[key].update(test=int(flag[n:].sum()), historic_test=int((flag[n:] & hard_test).sum()))
        report[tag] = rows
        print(tag, [(k, v['all'], v['unchallenged'], v['test']) for k, v in rows.items()], flush=True)
    report['method'] = ('Estimate the joint manifest likelihood independently under both outcomes within each dominant '
        'service and peak-spending band. A Chow-Liu tree learns the strongest pairwise dependencies among eight manifest '
        'variables. Structure and probability estimates use disjoint orders. Compare the same field marginals under '
        'independence, pooled structure, and outcome-specific structure. The two validations reuse observed passengers.')
    path = ROOT / 'reports/nov23_matched_learning_curve/receipt_conditioned_manifest_trees_n30.json'
    path.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    with threadpool_limits(2):
        run()
