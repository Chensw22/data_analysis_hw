"""Fit an outcome booster whose likelihood includes an anchored ambiguity component."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT = ART / 'dec01_train_manifest_mixture_likelihood'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/train_manifest_mixture_likelihood_d01.json'
TAGS = ('mix-likelihood-30071', 'mix-likelihood-39623', 'contiguous')
MODES = ('native', 'posthoc_blend', 'constant_weight_training', 'varying_weight_training')


def bernoulli_score(label, logits, anchor, fraction):
    g = expit(logits)
    p = ((1 - fraction) * g + fraction * anchor).clip(1.e-6, 1 - 1.e-6)
    chain = (1 - fraction) * g * (1 - g)
    variance = p * (1 - p)
    # Fisher curvature is positive even where the probability mixture has non-convex observed curvature.
    return (p - label) * chain / variance, np.square(chain) / variance


def residual_weight(views, y, group, train, query, seed):
    # The uncertainty is defined by predictions from views that have seen no held orders.
    split = allocation(group[train], seed, 3)
    values = np.empty((len(train), len(views)))
    complete = []
    for k in range(3):
        t, h = train[split != k], train[split == k]
        assert not np.isin(group[t], group[h]).any()
        score = np.column_stack([
            boost().fit(a[t], y[t]).predict_proba(a[np.r_[h, query]])[:, 1] for a in views
        ])
        values[split == k] = score[:len(h)]
        complete.append(score[len(h):])
    assert np.isfinite(values).all()

    def weights(p):
        ambiguity = 1 - abs(2 * p.mean(1) - 1)
        disagreement = p.max(1) - p.min(1)
        return .12 + .5 * (.6 * ambiguity + .4 * disagreement)

    # Average the fold-specific uncertainty after computing each pair of view statistics.
    return weights(values), np.mean([weights(x) for x in complete], axis=0)


def as_mixture(x, y, train, query, reference, f_train, f_query):
    def objective(label, logits):
        score, curvature = bernoulli_score(label, logits, reference[train], f_train)
        return score, curvature.clip(.012, None)

    learner = lgb.LGBMClassifier(objective=objective, n_estimators=140, learning_rate=.045,
                                  num_leaves=13, min_child_samples=40, reg_lambda=4,
                                  verbosity=-1, n_jobs=1, boost_from_average=False)
    learner.fit(x[train], y[train])
    probabilities = expit(learner.predict(x[query], raw_score=True))
    return (1 - f_query) * probabilities + f_query * reference[query]


def predict(views, x, y, group, reference, train, query, seed):
    assert not np.isin(group[train], group[query]).any()
    f_train, f_query = residual_weight(views, y, group, train, query, seed)
    native = boost().set_params(n_estimators=140, learning_rate=.045).fit(x[train], y[train]).predict_proba(x[query])[:, 1]
    blend = (1 - f_query) * native + f_query * reference[query]
    uniform = as_mixture(x, y, train, query, reference, f_train.mean(), f_train.mean())
    learned = as_mixture(x, y, train, query, reference, f_train, f_query)
    return np.column_stack((native, blend, uniform, learned)), f_query


def run():
    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{v}.csv') for v in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    np.testing.assert_array_equal(frame.Transported.iloc[:n], y)
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    early = ~np.isin(group[:n], group[:n][later])
    reg, bills, cabin, party = matrices(frame)
    x = np.column_stack((reg, bills, cabin, party))
    views = (np.column_stack((reg, cabin, party)), np.column_stack((reg, bills)), x)
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as archive:
        np.testing.assert_array_equal(archive['ids'], ids)
        reference = expit(np.where(parent, 1., -1.) * archive['conf'].clip(.0001, 7))
    active = frame[FEES].gt(0).to_numpy()
    solo = ~frame.PassengerId.str[:4].duplicated(keep=False).to_numpy()
    mixed = active[:, [1, 2]].any(1) & active[:, [0, 3, 4]].any(1) & frame.CryoSleep.eq(False).to_numpy()
    zero = ~active.any(1) & frame.CryoSleep.eq(True).to_numpy()
    wrong = y != parent[:n]
    scopes = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=later,
                  solo_mixed_awake=known & solo[:n] & mixed[:n], solo_zero_sleep=known & solo[:n] & zero[:n])

    def assess(flag):
        return {k: count(flag[:n], m, wrong) for k, m in scopes.items()} | {'test': int(flag[n:].sum())}

    OUT.mkdir(exist_ok=True)
    results, all_flags = {}, []
    for i, tag in enumerate(TAGS):
        fold = group[:n] * 4 // (group.max() + 1) if tag == 'contiguous' else allocation(group[:n], tag, 4)
        scores = np.full((len(ids), len(MODES)), np.nan)
        fraction = np.full(len(ids), np.nan)
        for k in range(5):
            train = np.flatnonzero(early & (fold != k))
            query = np.flatnonzero(fold == k) if k < 4 else np.arange(n, len(ids))
            scores[query], fraction[query] = predict(views, x, y, group, reference, train, query, 15773 + 17 * i + k)
        assert np.isfinite(scores).all() and np.isfinite(fraction).all()
        tree, blend, uniform, mixed_score = ((scores >= .5) != parent[:, None]).T
        rules = dict(native=tree, posthoc=blend, uniform=uniform, mixture=mixed_score,
                     mixture_only=mixed_score & ~tree & ~blend & ~uniform,
                     jointly_trained=mixed_score & uniform & ~tree & ~blend)
        all_flags.append(rules)
        p = scores[:n][known].clip(.0001, .9999)
        truth = y[known, None]
        results[tag] = dict(correct=dict(zip(MODES, ((p >= .5) == truth).sum(0).tolist())),
                            log_loss=dict(zip(MODES, -np.where(truth, np.log(p), np.log1p(-p)).mean(0))),
                            fractions=np.quantile(fraction, [0, .25, .5, .75, 1]).tolist(),
                            actions={k: assess(v) for k, v in rules.items()})
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, parent=parent, scores=scores, fraction=fraction, **rules)
        print(tag, results[tag]['correct'], results[tag]['actions']['mixture_only'], flush=True)
    repeated = {k: np.count_nonzero([v[k] for v in all_flags], axis=0) >= 2 for k in all_flags[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611, splits=results, repeated={k: assess(v) for k, v in repeated.items()},
        method='Use the archived signed confidence as a fixed probability component alongside a full booster. '
               'Train with likelihood of their probability mixture and positive Fisher curvature. '
               'Uncertainty weights use cross-fitted opinions from complementary raw feature views. Compare '
               'constant weight and post-hoc probability averaging. All new fitting excludes later orders. '
               'The fixed incumbent probability proxy reflects historical exploration on these passengers. '
               'The weights are a predictive regularizer based on model uncertainty.'), indent=2) + '\n')
    print({k: assess(v) for k, v in repeated.items()}, flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
