"""Estimate transport from context-adjusted sleep and detailed spending behavior."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT = ART / 'dec01_orthogonalize_sleep_and_spending'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/orthogonalize_sleep_and_spending_d01.json'
TAGS = ('behavior-decomposition-72469', 'behavior-decomposition-27329', 'contiguous')
MODES = ('native', 'raw_moments', 'residual_moments', 'orthogonal_least_squares')


def designs(frame):
    # Remove the behavior variables from the inputs to the nuisance estimators.
    masked = frame.copy()
    masked['CryoSleep'] = None
    masked.loc[:, FEES] = 0
    register, _, cabin, _ = matrices(masked)
    context = np.column_stack((register, cabin, frame.PassengerId.str[:4].duplicated(keep=False)))
    raw_bills = frame[FEES]
    observed = raw_bills.notna().all(axis=1).to_numpy()
    amounts = raw_bills.fillna(0).to_numpy()
    personal, retail = amounts[:, [0, 3, 4]].sum(1), amounts[:, [1, 2]].sum(1)
    total = personal + retail
    awake = frame.CryoSleep.eq(False).to_numpy()
    sleep = frame.CryoSleep.eq(True).to_numpy()
    mixed = (personal > 0) & (retail > 0)
    zero = total == 0
    share = retail / total.clip(1)
    behavior = np.column_stack((sleep, awake, zero & observed, ~observed, mixed, (retail > 0) & (personal == 0),
        (personal > 0) & (retail == 0), sleep & zero, awake & mixed, np.log1p(amounts) / 7,
        (share - .5) * mixed, np.log1p(total) / 8, (amounts > 0).sum(1) / 5))
    heterogeneity = np.column_stack((np.ones(len(frame)), frame.HomePlanet.eq('Earth'), frame.HomePlanet.eq('Mars'),
                                     frame.Age.lt(13), frame.Age.gt(42), frame.VIP.eq(True)))
    return context, behavior, heterogeneity, awake & mixed, sleep & zero


def moments(context, behavior, y, train, query):
    model = boost().fit(context[train], y[train])
    projected = []
    for z in behavior.T:
        continuous = lgb.LGBMRegressor(n_estimators=80, learning_rate=.06, num_leaves=9, min_child_samples=45,
                                       reg_lambda=4, n_jobs=1, verbosity=-1)
        continuous.fit(context[train], z[train])
        projected.append(continuous.predict(context[query]).clip(z[train].min(), z[train].max()))
    return model.predict_proba(context[query])[:, 1], np.column_stack(projected)


def fit_fold(context, behavior, modifiers, group, y, train, query, seed):
    assert not np.isin(group[train], group[query]).any()
    bank = allocation(group[train], seed, 3)
    chance = np.empty(len(train))
    expected = np.empty((len(train), behavior.shape[1]))
    predictions = []
    for k in range(3):
        t, h = train[bank != k], train[bank == k]
        assert not np.isin(group[t], group[h]).any()
        p, e = moments(context, behavior, y, t, np.r_[h, query])
        chance[bank == k], expected[bank == k] = p[:len(h)], e[:len(h)]
        predictions.append(np.column_stack((p[len(h):], e[len(h):])))
    common = np.mean(predictions, axis=0)
    qr_chance, qr_expected = common[:, 0], common[:, 1:]
    native_raw = np.column_stack((context, behavior))
    native = boost().fit(native_raw[train], y[train]).predict_proba(native_raw[query])[:, 1]

    def interactions(x, rows):
        return (x[:, :, None] * modifiers[rows, None, :]).reshape(len(rows), -1)

    raw = interactions(behavior[train], train)
    qr_raw = interactions(behavior[query], query)
    residual = interactions(behavior[train] - expected, train)
    qr_residual = interactions(behavior[query] - qr_expected, query)
    adjustment = lambda p, e: np.column_stack((logit(p.clip(.01, .99)), e))
    basis, ask = adjustment(chance, expected), adjustment(qr_chance, qr_expected)
    arms = [native]
    for source, dest in ((raw, qr_raw), (residual, qr_residual)):
        model = LogisticRegression(C=.65, max_iter=400).fit(np.column_stack((basis, source)), y[train])
        arms.append(model.predict_proba(np.column_stack((ask, dest)))[:, 1])
    signed_response = y[train].astype(float) - chance
    partial = Ridge(alpha=28, fit_intercept=False).fit(residual, signed_response)
    arms.append((qr_chance + partial.predict(qr_residual)).clip(.005, .995))
    return np.column_stack(arms)


def run():
    ids, y, parent, known, late, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{v}.csv') for v in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    np.testing.assert_array_equal(frame.Transported.iloc[:n], y)
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    solo = ~frame.PassengerId.str[:4].duplicated(keep=False).to_numpy()
    early = ~np.isin(group[:n], group[:n][late])
    x, b, h, mixed_awake, zero_sleep = designs(frame)
    wrong = parent[:n] != y
    scopes = dict(all=known, solo=known & solo[:n], solo_common=known & solo[:n] & common[:n],
                  solo_persistent=known & solo[:n] & persistent[:n], late=late,
                  awake_mixed_no=known & solo[:n] & mixed_awake[:n] & ~parent[:n],
                  awake_mixed_yes=known & solo[:n] & mixed_awake[:n] & parent[:n],
                  sleep_zero_yes=known & solo[:n] & zero_sleep[:n] & parent[:n])
    assert int((wrong & common[:n] & scopes['awake_mixed_no']).sum()) == 295
    assert int((wrong & common[:n] & scopes['awake_mixed_yes']).sum()) == 122
    assert int((wrong & common[:n] & scopes['sleep_zero_yes']).sum()) == 233
    priority = solo & (mixed_awake | zero_sleep)

    def measure(a):
        return {k: count(a[:n], mask, wrong) for k, mask in scopes.items()} | {'test': int(a[n:].sum())}

    OUT.mkdir(exist_ok=True)
    records, changes, scores = {}, [], {}
    for i, tag in enumerate(TAGS):
        fold = group[:n] * 4 // (group.max() + 1) if tag == 'contiguous' else allocation(group[:n], tag, 4)
        p = np.full((len(ids), len(MODES)), np.nan)
        for k in range(5):
            t = np.flatnonzero(early & (fold != k))
            q = np.flatnonzero(fold == k) if k < 4 else np.arange(n, len(ids))
            p[q] = fit_fold(x, b, h, group, y, t, q, 40699 + 11 * i + k)
        assert np.isfinite(p).all()
        native, ordinary, residual, partial = ((p >= .5) != parent[:, None]).T
        actions = dict(native=native, raw=ordinary, residual=residual, partial=partial,
                       residual_only=residual & ~ordinary & ~native,
                       two_adjustments=residual & partial & ~ordinary & ~native,
                       priority_both=priority & residual & partial & ~ordinary & ~native)
        records[tag] = dict(actions={k: measure(v) for k, v in actions.items()},
            correct=dict(zip(MODES, ((p[:n][known] >= .5) == y[known, None]).sum(0).tolist())),
            log_loss=dict(zip(MODES, (np.logaddexp(0, logit(p[:n][known].clip(.005, .995))) -
                                    y[known, None] * logit(p[:n][known].clip(.005, .995))).mean(0).tolist())))
        changes.append(actions)
        scores[f'pred_{i}'] = p
        print(tag, records[tag]['correct'], records[tag]['actions']['two_adjustments'], flush=True)
    repeated = {name: np.count_nonzero([a[name] for a in changes], axis=0) >= 2 for name in changes[0]}
    np.savez_compressed(OUT / 'aligned.npz', ids=ids, y=y, parent=parent, **scores, **repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611, splits=records,
        repeated={k: measure(v) for k, v in repeated.items()}, method='Cross-fit outcome probabilities and '
        'seventeen observed sleep and spending moments using registration, age and cabin. Partially pool '
        'behavior contrasts by origin and age. Compare a raw-moment classifier, a residualized classifier '
        'and a joint residual-on-residual fit with a full-feature booster. The effects are predictive '
        'associations between observed outcomes and covariates. Three booking splits exclude all late '
        'labels. Test repetitions vary only the nuisance fold assignment.'), indent=2) + '\n')
    print({k: measure(v) for k, v in repeated.items()}, flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
