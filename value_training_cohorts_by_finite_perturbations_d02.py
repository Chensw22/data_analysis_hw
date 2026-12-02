"""Measure label-bearing training cohorts by finite changes in other bookings' accuracy."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.linalg import hadamard
from scipy.special import expit
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT = ART / 'dec02_value_training_cohorts_by_finite_perturbations'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/value_training_cohorts_by_finite_perturbations_d02.json'
TAGS = ('finite-training-value-25469', 'finite-training-value-92177', 'contiguous')
MODES = ('uniform', 'actual_value', 'shuffled_value', 'opposing_value')
COHORTS = ('solo_awake_mixed', 'solo_asleep_no_positive', 'other_solo', 'multi')
N_CELLS = 4 * len(COHORTS)
CONTRASTS = hadamard(N_CELLS)[1:]


def normalized_weights(cell, shift):
    group = cell // len(COHORTS)
    weight = np.exp(shift[cell])
    mass = np.bincount(group, minlength=4)
    altered = np.bincount(group, weights=weight, minlength=4).clip(1.e-12)
    weights = weight * (mass / altered)[group]
    np.testing.assert_allclose(np.bincount(group, weights=weights, minlength=4), mass, atol=1.e-8)
    return weights


def booster(x, y, prior, train, query, weight, rounds):
    options = dict(objective='binary', verbosity=-1, num_threads=1, deterministic=True, force_col_wise=True,
                   num_leaves=11, learning_rate=.055, min_data_in_leaf=45, lambda_l2=5)
    table = lgb.Dataset(x[train], label=y[train].astype(float), init_score=prior[train], weight=weight)
    model = lgb.train(options, table, num_boost_round=rounds)
    return prior[query] + model.predict(x[query], raw_score=True)


def value_from_other_orders(x, y, prior, cell, train, measure):
    counts = np.bincount(cell[train], minlength=N_CELLS)
    assert (counts > 0).all()
    curves = []
    signed = 2 * y[measure].astype(float) - 1
    for direction in CONTRASTS:
        controls, raw_accuracy, soft_accuracy = [], [], []
        for sign in (-1., 1.):
            w = normalized_weights(cell[train], .45 * direction * sign)
            shift = np.log(np.bincount(cell[train], weights=w, minlength=N_CELLS) / counts)
            z = booster(x, y, prior, train, measure, w, rounds=55)
            controls.append(shift)
            raw_accuracy.append((signed * z > 0).mean())
            soft_accuracy.append(expit(signed * z / .35).mean())
        curves.append((controls[1] - controls[0], raw_accuracy[1] - raw_accuracy[0],
                       soft_accuracy[1] - soft_accuracy[0]))
    data = np.stack([v[0] for v in curves])
    quality = np.array([v[2] for v in curves])
    model = Ridge(alpha=1.4, fit_intercept=False).fit(data, quality)
    return model.coef_, float(np.mean(abs(quality))), float(np.mean([abs(v[1]) for v in curves]))


def train_fold(x, y, prior, cell, group, train, query, seed):
    assert not np.isin(group[train], group[query]).any()
    halves = allocation(group[train], seed, 2)
    scores = []
    for k in (0, 1):
        fit, check = train[halves == k], train[halves != k]
        assert not np.isin(group[fit], group[check]).any()
        scores.append(value_from_other_orders(x, y, prior, cell, fit, check))
    first, second = (v[0] for v in scores)
    coalition = (first + second) / 2
    scale = np.sqrt(np.average(coalition**2, weights=np.bincount(cell[train], minlength=N_CELLS))).clip(1.e-5)
    agreement = np.sign(first) == np.sign(second)
    aligned = np.where(agreement, (.30 * coalition / scale).clip(-.5,.5), 0.)
    actual = normalized_weights(cell[train], aligned)
    fake = actual.copy()
    rng = np.random.default_rng(seed + 17)
    for c in range(4):
        ix = np.flatnonzero(cell[train] // len(COHORTS) == c)
        fake[ix] = rng.permutation(actual[ix])
    opposite = normalized_weights(cell[train], -aligned)
    outputs = [booster(x, y, prior, train, query, w, rounds=140) for w in
               (np.ones(len(train)), actual, fake, opposite)]
    details = dict(values=np.column_stack((first, second)).tolist(), matching_directions=int(agreement.sum()),
                   applied_log_weights=aligned.tolist(),
                   support_mean_soft_and_discrete_effect=[[v[1], v[2]] for v in scores],
                   weight_min=float(actual.min()), weight_max=float(actual.max()))
    return np.column_stack(outputs), details


def run():
    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{s}.csv', usecols=lambda c: c != 'Name')
                       for s in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    np.testing.assert_array_equal(frame.Transported.iloc[:n], y)
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    early = known & ~np.isin(group[:n], group[:n][later])
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as z:
        np.testing.assert_array_equal(z['ids'], ids)
        prior = np.where(parent, 1., -1.) * z['conf'].clip(.0001, 7)
    solo = ~frame.PassengerId.str[:4].duplicated(keep=False).to_numpy()
    active = frame[FEES].gt(0).to_numpy()
    mixed = (active[:, [1, 2]].any(1) & active[:, [0, 3, 4]].any(1) & frame.CryoSleep.eq(False).to_numpy())
    rest = ~active.any(1) & frame.CryoSleep.eq(True).to_numpy()
    cohort = np.select((solo & mixed, solo & rest, solo), [0, 1, 2], default=3)
    wrong = y != parent[:n]
    cell = len(COHORTS) * (2 * parent[:n] + wrong) + cohort[:n]
    x = np.column_stack((*matrices(frame), prior / 4))
    scopes = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=later,
                  solo_mixed=known & (cohort[:n] == 0), solo_sleep=known & (cohort[:n] == 1))

    def assess(a):
        return {k: count(a[:n], m, wrong) for k, m in scopes.items()} | {'test': int(a[n:].sum())}

    OUT.mkdir(exist_ok=True)
    results, actions = {}, []
    for i, tag in enumerate(TAGS):
        fold = group[:n] * 4 // (group.max() + 1) if tag == 'contiguous' else allocation(group[:n], tag, 4)
        p = np.full((len(ids), len(MODES)), np.nan)
        diagnostics = []
        for k in range(5):
            t = np.flatnonzero(early & (fold != k))
            q = np.flatnonzero(fold == k) if k < 4 else np.arange(n, len(ids))
            p[q], detail = train_fold(x, y, prior, cell, group, t, q, 14533 + 11 * i + k)
            diagnostics.append(detail)
        assert np.isfinite(p).all()
        plain, real, fake, oppose = ((p >= 0) != parent[:, None]).T
        moves = dict(plain=plain, real=real, fake=fake, opposite=oppose,
                     distinct=real & ~plain & ~fake & ~oppose,
                     preserved_by_value=~real & plain & fake & oppose)
        actions.append(moves)
        results[tag] = dict(correct=dict(zip(MODES, ((p[:n][known] >= 0) == y[known, None]).sum(0).tolist())),
                            actions={k: assess(a) for k, a in moves.items()}, perturbations=diagnostics)
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, parent=parent, p=p, **moves)
        print(tag, results[tag]['correct'], results[tag]['actions']['distinct'], flush=True)
    repeated = {name: np.count_nonzero([m[name] for m in actions], axis=0) >= 2 for name in actions[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611, design_cohorts=COHORTS, splits=results,
        repeated={k: assess(a) for k, a in repeated.items()},
        method='Use finite, paired positive and negative weight perturbations across sixteen training cohorts. '
               'Every fit measures its effect on a distinct bank of bookings. Preserve exact weight mass '
               'within baseline decision and correctness strata, so a larger error class does not create a '
               'spurious benefit. Estimate cohort weight effects from a balanced orthogonal contrast design '
               'and retain directions supported by both inner banks. Compare equal, shuffled and reversed '
               'training weights. Later labels never enter measurement or training. The parent margin was '
               'developed in historical experiments on this roster.'), indent=2) + '\n')
    print({k: assess(a) for k, a in repeated.items()}, flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
