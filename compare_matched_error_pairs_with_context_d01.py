"""Estimate release error odds by comparing held passengers to matched references."""
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import logit, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT = ART / 'dec01_compare_matched_error_pairs_with_context'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/compare_matched_error_pairs_with_context_d01.json'
TAGS = ('matched-context-72139', 'matched-context-85163', 'contiguous')
MODES = ('individual', 'difference_only', 'pair_context')
WIDTH = 10


def nearest(x, groups, parent, source, query):
    found = np.empty((len(query), WIDTH), int)
    distances = np.empty_like(found, dtype=float)
    assert all(np.unique(groups[source[parent[source] == v]]).size > WIDTH for v in (False, True))
    shortlist = min(40, len(source))
    for start in range(0, len(query), 128):
        end = min(start + 128, len(query))
        rows = query[start:end]
        d = cdist(x[rows], x[source], 'sqeuclidean') / x.shape[1]
        forbidden = (parent[rows, None] != parent[source]) | (groups[rows, None] == groups[source])
        d[forbidden] = np.inf
        close = np.argpartition(d, shortlist - 1, axis=1)[:, :shortlist]
        close = np.take_along_axis(close, np.argsort(np.take_along_axis(d, close, axis=1), axis=1), axis=1)
        for j, indices in enumerate(close):
            _, first = np.unique(groups[source[indices]], return_index=True)
            take = indices[np.sort(first)[:WIDTH]]
            if len(take) < WIDTH or not np.isfinite(d[j, take]).all():
                available = np.flatnonzero(np.isfinite(d[j]))
                order = available[np.argsort(d[j, available], kind='stable')]
                _, unique = np.unique(groups[source[order]], return_index=True)
                take = order[np.sort(unique)[:WIDTH]]
            found[start + j] = source[take]
            distances[start + j] = d[j, take]
    assert np.isfinite(distances).all() and not (groups[query, None] == groups[found]).any()
    return found, distances


def features(x, side, a, b, use_context):
    delta = x[a] - x[b]
    direct = np.column_stack((delta, side[a]))
    if use_context:
        return np.column_stack((direct, (x[a] + x[b]) / 2, abs(delta)))
    return direct


def train_pairs(x, groups, parent, wrong, grow):
    neighbor, _ = nearest(x, groups, parent, grow, grow)
    a, b = np.repeat(grow, WIDTH), neighbor.ravel()
    use = wrong[a] != wrong[b]
    # Select pairs by covariates before retaining opposite observed outcomes.
    # Include both orders and enforce antisymmetry when scoring them afterward.
    a, b = a[use], b[use]
    first, second = np.r_[a, b], np.r_[b, a]
    assert not np.any(groups[first] == groups[second])
    models = [boost().set_params(n_estimators=145, min_child_samples=50).fit(
        features(x, parent, first, second, contextual), wrong[first]) for contextual in (False, True)]
    return models, int(use.sum())


def pair_estimates(models, x, groups, side, risk, readout, query):
    neighbors, d = nearest(x, groups, side, readout, query)
    weights = softmax(-2 * d, axis=1)
    a, b = np.repeat(query, WIDTH), neighbors.ravel()
    scores = []
    for contextual, model in zip((False, True), models, strict=True):
        forward, reverse = model.predict(features(x, side, a, b, contextual), raw_score=True), model.predict(
            features(x, side, b, a, contextual), raw_score=True)
        contrast = (forward - reverse).reshape(neighbors.shape) / 2
        scores.append((weights * (contrast + risk[neighbors])).sum(1))
    return np.column_stack(scores)


def predict(raw, controls, parent, groups, wrong, train, query, seed):
    assert not np.isin(groups[train], groups[query]).any()
    x = ((raw - raw[train].mean(0)) / raw[train].std(0).clip(.15)).clip(-5, 5)
    bank = allocation(groups[train], seed, 3)
    results, pair_count = [], []
    for j in range(3):
        grow, anchor, calibration = (train[bank == (j + offset) % 3] for offset in range(3))
        assert not np.isin(groups[grow], groups[np.r_[anchor, calibration, query]]).any()
        assert not np.isin(groups[anchor], groups[calibration]).any()
        target = np.r_[calibration, query]
        model = boost().fit(np.column_stack((x[grow], parent[grow])), wrong[grow])
        estimate = np.full(len(x), np.nan)
        rows = np.r_[anchor, target]
        estimate[rows] = model.predict(np.column_stack((x[rows], parent[rows])), raw_score=True)
        comparators, total = train_pairs(x, groups, parent, wrong, grow)
        p = pair_estimates(comparators, x, groups, parent, estimate, anchor, target)
        base = np.column_stack((controls[target], estimate[target]))
        features_by_model = (base, np.column_stack((base, p[:, 0] - estimate[target])),
                             np.column_stack((base, p[:, 0] - estimate[target], p[:, 1] - p[:, 0])))
        scores = []
        n = len(calibration)
        for input_data in features_by_model:
            adjust = LogisticRegression(C=.3, max_iter=400).fit(input_data[:n], wrong[calibration])
            scores.append(adjust.predict_proba(input_data[n:])[:, 1])
        results.append(np.column_stack(scores))
        pair_count.append(total)
    return np.mean(results, axis=0), pair_count


def run():
    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{s}.csv') for s in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    np.testing.assert_array_equal(frame.Transported.iloc[:n], y)
    groups = frame.PassengerId.str[:4].astype(int).to_numpy()
    early = known & ~np.isin(groups[:n], groups[:n][later])
    solo = ~frame.PassengerId.str[:4].duplicated(keep=False).to_numpy()
    bills = frame[FEES].gt(0).to_numpy()
    mixed = bills[:, [1, 2]].any(1) & bills[:, [0, 3, 4]].any(1) & frame.CryoSleep.eq(False).to_numpy()
    zero = ~bills.any(1) & frame.CryoSleep.eq(True).to_numpy()
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as packet:
        np.testing.assert_array_equal(ids, packet['ids'])
        conf = packet['conf'].clip(.0001, 7)
    raw = np.column_stack((*matrices(frame), conf / 3))
    context = np.column_stack((parent, conf, conf * parent, solo, mixed, zero, frame.HomePlanet.eq('Earth')))
    wrong = y != parent[:n]
    scopes = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=later,
                  solo_mixed=known & solo[:n] & mixed[:n], solo_zero=known & solo[:n] & zero[:n])

    def measure(flag):
        return {k: count(flag[:n], m, wrong) for k, m in scopes.items()} | {'test': int(flag[n:].sum())}

    OUT.mkdir(exist_ok=True)
    results, changes = {}, []
    for i, tag in enumerate(TAGS):
        folds = groups[:n] * 4 // (groups.max() + 1) if tag == 'contiguous' else allocation(groups[:n], tag, 4)
        p = np.full((len(ids), len(MODES)), np.nan)
        sizes = []
        for k in range(5):
            train = np.flatnonzero(early & (folds != k))
            query = np.flatnonzero(folds == k) if k < 4 else np.arange(n, len(ids))
            p[query], used = predict(raw, context, parent, groups, wrong, train, query, 76259 + 17 * i + k)
            sizes.append(used)
        assert np.isfinite(p).all()
        point, rank, contextual = (p > .5).T
        flags = dict(individual=point, difference=rank, contextual=contextual,
                     contextual_only=contextual & ~point & ~rank, both_pairs=contextual & rank & ~point)
        changes.append(flags)
        pred = p[:n][known].clip(.0001, .9999)
        score = logit(pred)
        ranking = {}
        for mode, risks in zip(MODES, p.T, strict=True):
            cutoff = np.quantile(risks[:n][early], .95)
            discovered = later & (risks[:n] >= cutoff)
            ranking[mode] = dict(average_precision=float(average_precision_score(wrong[known], risks[:n][known])),
                                 later_average_precision=float(average_precision_score(wrong[later], risks[:n][later])),
                                 later_at_early_cutoff=count(discovered, later, wrong), test_max=float(risks[n:].max()))
        losses = (np.logaddexp(0, score) - wrong[known, None] * score).mean(0).tolist()
        results[tag] = dict(pair_counts=sizes, actions={k: measure(v) for k, v in flags.items()},
                            loss=dict(zip(MODES, losses)), ranking=ranking)
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, parent=parent, p=p, **flags)
        print(tag, results[tag]['loss'], results[tag]['actions']['contextual_only'], flush=True)
    repeated = {name: np.count_nonzero([v[name] for v in changes], axis=0) >= 2 for name in changes[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611, splits=results, repeated={k: measure(v) for k, v in repeated.items()},
        method='Choose same-direction matched pairs with distinct booking IDs using only observed fields. '
               'For pairs with opposite correctness, learn a nonlinear comparison and antisymmetrize its logits. '
               'Recover a passenger-level error estimate using covariate-matched reference risks from a '
               'different booking bank. Calibrate on a third bank and contrast pointwise, difference-only '
               'and pair-context estimates. All fits exclude the outer and reserved later bookings. '
               'Test models use different three-bank allocations on the same early labeled pool.'), indent=2) + '\n')
    print({k: measure(v) for k, v in repeated.items()}, flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
