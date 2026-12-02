"""Test whether closely matched passengers with conflicting outcomes predict held errors."""
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from learn_three_action_repair_policy_d02 import OUT as CLEAN
from paired_view_interactions_n28 import matrices
from rebuild_reserved_order_models_d02 import TAGS
from route_archived_corrections_on_later_bookings_d02 import OUT as HISTORY
from scored_missing_receipts_d01 import load

OUT = ART / 'dec02_local_outcome_collisions'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/learn_from_local_outcome_collisions_d02.json'
ARMS = ('direct', 'local_average', 'unbalanced_pair_weights', 'shuffled_collisions', 'balanced_collisions')
NEIGHBORS = 9


def nearest_orders(metric, group, donor, query):
    assert not np.isin(group[donor], group[query]).any()
    rows = np.empty((len(query), NEIGHBORS), dtype=int)
    distance = np.empty(rows.shape, dtype=float)
    for left in range(0, len(query), 128):
        block = slice(left, left + 128)
        d = cdist(metric[query[block]], metric[donor], 'sqeuclidean')
        for k in range(NEIGHBORS):
            at = d.argmin(1)
            distance[block, k] = np.take_along_axis(d, at[:, None], axis=1)[:, 0]
            rows[block, k] = donor[at]
            d[group[donor[at], None] == group[donor]] = np.inf
    assert np.isfinite(distance).all()
    assert (np.diff(np.sort(group[rows], axis=1), axis=1) > 0).all()
    return rows, distance


def weights(distance):
    scale = np.maximum(.15, distance[:, -1])
    raw = np.exp(-(distance-distance[:, :1])/scale[:, None])
    return raw / raw.sum(1, keepdims=True)


def preserve_marginals(kernel, left, right):
    coupling = (left[:, :, None] * right[:, None, :]) * kernel.clip(1.e-12, None)
    for _ in range(28):
        coupling *= (left / coupling.sum(2))[:, :, None]
        coupling *= (right / coupling.sum(1))[:, None, :]
    # Downscale oversupplied margins and allocate the remaining equal deficits.
    coupling *= np.minimum(1., left / coupling.sum(2))[:, :, None]
    coupling *= np.minimum(1., right / coupling.sum(1))[:, None, :]
    missing_a = (left - coupling.sum(2)).clip(0.)
    missing_b = (right - coupling.sum(1)).clip(0.)
    coupling += missing_a[:, :, None] * missing_b[:, None, :] / missing_a.sum(1).clip(1.e-14)[:, None, None]
    np.testing.assert_allclose(coupling.sum(2), left, rtol=0., atol=1.e-11)
    np.testing.assert_allclose(coupling.sum(1), right, rtol=0., atol=1.e-11)
    return coupling


def collision_features(metric, group, y, alpha, beta, query):
    a, d_a = nearest_orders(metric, group, alpha, query)
    b, d_b = nearest_orders(metric, group, beta, query)
    wa, wb = weights(d_a), weights(d_b)
    ya, yb = y[a], y[b]
    mean_a, mean_b = (wa * ya).sum(1), (wb * yb).sum(1)
    combined = .5 * (mean_a + mean_b)
    different = ya[:, :, None] != yb[:, None, :]
    joint = wa[:, :, None] * wb[:, None, :]
    opposite = np.sum(joint * different, axis=(1, 2))
    np.testing.assert_allclose(opposite, mean_a + mean_b - 2*mean_a*mean_b, atol=1.e-7)
    # Move mass toward donors that also resemble each other, not just the target passenger.
    separation = np.square(metric[a, None, :] - metric[b[:, None, :], :]).sum(3)
    tight = np.maximum(.12, (d_a[:, -1] + d_b[:, -1]) / 2)
    affinity = np.exp(-separation / tight[:, None, None])
    near = joint * affinity
    paired = near.sum((1, 2)).clip(1.e-12)
    conflict = (near * different).sum((1, 2)) / paired
    local = np.column_stack((logit((combined * .9 + .05)), abs(mean_a-mean_b), opposite,
                             np.log1p(d_a[:, -1] + d_b[:, -1]), np.log(paired).clip(-8, 0)))
    balanced = (preserve_marginals(affinity, wa, wb) * different).sum((1, 2))
    contrasts = [np.column_stack((p - opposite, (p - opposite) * (2*combined-1))) for p in (conflict, balanced)]
    return local, *contrasts


def swap(values, strata, group, seed):
    rng = np.random.default_rng(seed)
    donor = np.arange(len(values))
    for code in np.unique(strata):
        rows = rng.permutation(np.flatnonzero(code == strata))
        rows = rows[np.argsort(group[rows], kind='stable')]
        gap = int(np.unique(group[rows], return_counts=True)[1].max())
        if 2 * gap <= len(rows):
            donor[rows] = np.roll(rows, gap)
    np.testing.assert_array_equal(np.sort(donor), np.arange(len(values)))
    np.testing.assert_array_equal(strata[donor], strata)
    same = donor != np.arange(len(values))
    assert (group[donor[same]] != group[same]).all()
    return values[donor], int(same.sum())


def fit_evidence(views, group, y, source, held, bank):
    assert not np.isin(group[source], group[held]).any()
    fit_views = [((x - x[source].mean(0)) / x[source].std(0).clip(.18)).clip(-5, 5) / np.sqrt(x.shape[1])
                 for x in views]
    metrics = (np.column_stack((fit_views[0], fit_views[2], fit_views[3])), np.column_stack(fit_views))
    first, second = [source[bank[source] == code] for code in np.unique(bank[source])]
    assert not np.isin(group[first], group[second]).any()
    summaries = [collision_features(metric, group, y, first, second, held) for metric in metrics]
    return tuple(np.column_stack(parts) for parts in zip(*summaries, strict=True))


def calibrate(views, group, profile, y, source, request, bank, base_train, base_query, seed):
    expected = np.full((len(source), 10), np.nan)
    unbalanced = np.full((len(source), 4), np.nan)
    conflict = np.full((len(source), 4), np.nan)
    pending = []
    for j in range(3):
        selected = bank[source] == j
        donor, calibration = source[~selected], source[selected]
        x1, x2, x3 = fit_evidence(views, group, y, donor, np.r_[calibration, request], bank)
        width = len(calibration)
        expected[selected], unbalanced[selected], conflict[selected] = x1[:width], x2[:width], x3[:width]
        pending.append((x1[width:], x2[width:], x3[width:]))
    assert np.isfinite(expected).all() and np.isfinite(unbalanced).all() and np.isfinite(conflict).all()
    q_expected, q_unbalanced, q_conflict = [np.mean(p, axis=0) for p in zip(*pending, strict=True)]
    left, right = (logit(s.clip(.002, .998)) for s in (base_train, base_query))
    native = np.column_stack((left, expected)), np.column_stack((right, q_expected))
    train_cell, query_cell = [6*profile[pos] + np.digitize(value.mean(1), [-2., -.8, 0., .8, 2.])
                              for pos, value in ((source, left), (request, right))]
    shuffled, train_count = swap(conflict, train_cell, group[source], seed)
    test_shuffled, query_count = swap(q_conflict, query_cell, group[request], seed+53)
    def add(pair):
        return tuple(np.column_stack((raw, insert, raw[:, :1]*insert)) for raw, insert in zip(native, pair, strict=True))
    arms = ((left, right), native, add((unbalanced, q_unbalanced)), add((shuffled, test_shuffled)),
            add((conflict, q_conflict)))
    estimates = []
    for train, test in arms:
        mu, width = train.mean(0), train.std(0).clip(.12)
        learner = LogisticRegression(C=.075, max_iter=300).fit((train-mu)/width, y[source])
        estimates.append(learner.predict_proba((test-mu)/width)[:, 1])
    return np.column_stack(estimates), dict(shuffled_training_rows=train_count, shuffled_query_rows=query_count,
        collision_scale=conflict.std(0).tolist(), unbalanced_scale=unbalanced.std(0).tolist(),
        support_overlap=np.mean(abs(conflict) < 1.e-10, axis=0).tolist())


def run():
    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/f'{part}.csv', usecols=lambda c:c!='Name')
                       for part in ('train','test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(y, frame.Transported.iloc[:n])
    with np.load(CLEAN/'design.npz') as packet:
        np.testing.assert_array_equal(ids, packet['ids'])
        np.testing.assert_array_equal(y, packet['y'])
        group, reserved, folds = (packet[k] for k in ('group','reserved','folds'))
    assert reserved[n:].all() and reserved[np.flatnonzero(later)].all()
    with np.load(HISTORY/'actions.npz') as archive:
        for key, vector in [('ids', ids), ('y', y), ('parent', parent)]:
            np.testing.assert_array_equal(archive[key], vector)
        uncovered = ~archive['full'].any(1)
    views = matrices(frame.drop(columns='Transported'))
    marked = frame[FEES].gt(0).to_numpy()
    slept = frame.CryoSleep.eq(True).to_numpy() & ~marked.any(1)
    mixed = frame.CryoSleep.eq(False).to_numpy() & marked[:, [1, 2]].any(1) & marked[:, [0, 3, 4]].any(1)
    profile = np.select((slept, mixed, ~marked.any(1)), (0, 1, 2), 3)
    deck = frame.Cabin.str.split('/', expand=True)[0].to_numpy(str)
    wrong = parent[:n] != y
    scopes = dict(all=known, later=later, common=known & common[:n], persistent=known & persistent[:n],
                  uncovered=known & persistent[:n] & uncovered[:n])
    scopes['uncovered_g'] = scopes['uncovered'] & slept[:n] & (deck[:n]=='G') & parent[:n]
    scopes['uncovered_f'] = scopes['uncovered'] & mixed[:n] & (deck[:n]=='F') & ~parent[:n]
    assert (scopes['uncovered'] & wrong).sum() == 482

    def assess(flag):
        return {name: count(flag[:n], mask, wrong) for name, mask in scopes.items()} | {'test': int(flag[n:].sum())}

    OUT.mkdir(exist_ok=True)
    result, observations = {}, []
    for i, (tag, fold) in enumerate(zip(TAGS, folds, strict=True)):
        scores = np.full((len(ids), len(ARMS)), np.nan)
        log = []
        for k in range(5):
            with np.load(CLEAN/f'{tag}_{k}_references.npz') as z:
                np.testing.assert_array_equal(z['ids'], ids)
                t, q, bank, n_train, n_query = (z[m] for m in ('train','query','bank','train_scores','query_scores'))
                np.testing.assert_array_equal(z['y_train'], y[t])
            np.testing.assert_array_equal(q, np.flatnonzero(fold == k))
            np.testing.assert_array_equal(t, np.flatnonzero(~reserved[:n] & (fold[:n] != k)))
            assert not reserved[t].any() and not np.isin(group[t], group[q]).any()
            scores[q], details = calibrate(views, group, profile, y, t, q, bank, n_train, n_query, 79997 + 31*i + k)
            log.append(dict(fold=k, train=len(t), query=len(q), **details))
        assert np.isfinite(scores).all()
        opposed = (scores >= .5) != parent[:, None]
        actions = dict(zip(ARMS, opposed.T, strict=True))
        actions['collision_only'] = opposed[:, -1] & ~opposed[:, :-1].any(1)
        observations.append(actions)
        valid = (scores[:n]>=.5) == y[:, None]
        result[tag] = dict(correct={name: dict(zip(ARMS, valid[mask].sum(0).tolist(), strict=True))
                                     for name, mask in scopes.items()},
                           actions={name: assess(flag) for name, flag in actions.items()}, fits=log)
        np.savez_compressed(OUT/f'{tag}.npz', ids=ids, y=y, parent=parent, scores=scores, fold=fold, **actions)
        print(tag, result[tag]['correct']['all'], result[tag]['actions']['collision_only']['uncovered'], flush=True)
    repeated = {name: np.count_nonzero([b[name] for b in observations], axis=0)>=2 for name in observations[0]}
    np.savez_compressed(OUT/'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    report = dict(reference=59199611, neighbors_per_bank=NEIGHBORS,
        errors={name: int((mask & wrong).sum()) for name, mask in scopes.items()}, splits=result,
        repeated={name: assess(move) for name, move in repeated.items()},
        method='Find nearest distinct bookings in two disjoint reference panels. Compute both independently weighted '
               'label disagreement and the disagreement between donors that also match each other. Rebalance the '
               'joint weights so each donor retains its original marginal probability. Test the difference in label '
               'disagreement with and without marginal rebalancing against the local mean and support controls. '
               'Reuse the isolated nested tree '
               'predictions, and add a placebo permuting the same inputs within coarse profile and prediction bands. '
               'All labels in reference builders and readouts come from early, explicitly separated bookings. The '
               'observed outcome differences measure local heterogeneity and do not identify true label corruption. '
               'The same reserved labels are used for evaluation across the three protocols, and none are fitted.')
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    print('repeated', {k:(v['all'],v['later'],v['uncovered'],v['test']) for k,v in report['repeated'].items()}, flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
