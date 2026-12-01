"""Test whether spread across disjoint training banks predicts release mistakes."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT = ART / 'dec01_calibrate_disjoint_model_uncertainty'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/calibrate_disjoint_model_uncertainty_d01.json'
TAGS = ('model-uncertainty-40627', 'model-uncertainty-81461', 'contiguous')
MODES = ('manifest', 'mean_opinions', 'shuffled_uncertainty', 'actual_uncertainty')


def opinions(x, group, y, train, query, seed):
    rows = np.r_[train, query]
    bank = allocation(group[rows], seed, 4)
    fit = np.full((len(rows), 4, 3), np.nan)
    for j in range(4):
        source = train[bank[:len(train)] == j]
        ask = rows[bank != j]
        assert not np.isin(group[source], group[ask]).any()
        scale = x[source].std(0).clip(.15)
        linear = LogisticRegression(C=.4, max_iter=400).fit(x[source] / scale, y[source])
        fit[bank != j, j, 0] = linear.predict_proba(x[ask] / scale)[:, 1]
        forest = ExtraTreesClassifier(n_estimators=60, min_samples_leaf=12, max_features=.7,
                                      n_jobs=1, random_state=seed + j).fit(x[source], y[source])
        fit[bank != j, j, 1] = forest.predict_proba(x[ask])[:, 1]
        fit[bank != j, j, 2] = boost().fit(x[source], y[source]).predict_proba(x[ask])[:, 1]
    return fit[~np.isnan(fit[:, :, 0])].reshape(len(rows), 3, 3)


def shuffled(rows, bands, spread, seed):
    rng = np.random.default_rng(seed)
    sample = spread.copy()
    for boundary in (np.arange(len(spread)) < rows, np.arange(len(spread)) >= rows):
        for key in np.unique(bands[boundary]):
            idx = np.flatnonzero(boundary & (bands == key))
            sample[idx] = spread[rng.permutation(idx)]
    return sample


def learn(x, context, parent, group, y, train, query, seed):
    rows = np.r_[train, query]
    n = len(train)
    raw = opinions(x, group, y, train, query, seed)
    orientation = np.where(parent[rows], -1., 1.)
    signed = logit(raw.clip(.002, .998)) * orientation[:, None, None]
    mean = signed.mean(1)
    spread = np.column_stack((signed.std(1), (signed >= 0).mean(1), np.ptp(signed, axis=1).mean(1)))
    bracket = np.quantile(mean[:n].mean(1), [.2, .4, .6, .8])
    bins = np.searchsorted(bracket, mean.mean(1)) + 5 * parent[rows]
    placebo = shuffled(n, bins, spread, seed + 3)
    base = context[rows]
    standard = np.column_stack((base, mean, mean * parent[rows, None]))
    with_spread = lambda values: np.column_stack((standard, values, values * mean.mean(1)[:, None]))
    target = y[train] != parent[train]
    models = []
    for dataset in (base, standard, with_spread(placebo), with_spread(spread)):
        model = LogisticRegression(C=.18, max_iter=400).fit(dataset[:n], target)
        models.append(model.predict_proba(dataset[n:])[:, 1])
    return np.column_stack(models)


def run():
    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{s}.csv') for s in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    early = known & ~np.isin(group[:n], group[:n][later])
    selected = frame[FEES].gt(0).to_numpy()
    solo = ~frame.PassengerId.str[:4].duplicated(keep=False).to_numpy()
    paid = selected.any(1)
    mixed = selected[:, [1, 2]].any(1) & selected[:, [0, 3, 4]].any(1)
    raw = np.column_stack(matrices(frame))
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as archive:
        np.testing.assert_array_equal(ids, archive['ids'])
        conf = archive['conf'].clip(0, 7)
    context = np.column_stack((parent, conf, conf * parent, solo, paid, mixed,
                              frame.CryoSleep.eq(True), frame.HomePlanet.eq('Earth'),
                              frame.Age.lt(13), frame[FEES].isna().any(axis=1), frame.Cabin.isna()))
    wrong = y != parent[:n]
    scopes = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=later,
                  solo=known & solo[:n], high_margin=known & (conf[:n] >= 1.5))

    def evaluate(flag):
        return {k: count(flag[:n], m, wrong) for k, m in scopes.items()} | {'test': int(flag[n:].sum())}

    results, changes = {}, []
    OUT.mkdir(exist_ok=True)
    for i, tag in enumerate(TAGS):
        fold = group[:n] * 4 // (group.max() + 1) if tag == 'contiguous' else allocation(group[:n], tag, 4)
        p = np.full((len(ids), len(MODES)), np.nan)
        for k in range(5):
            train = np.flatnonzero(early & (fold != k))
            query = np.flatnonzero(fold == k) if k < 4 else np.arange(n, len(ids))
            assert not np.isin(group[train], group[query]).any()
            p[query] = learn(raw, context, parent, group, y, train, query, 35339 + 11 * i + k)
        assert np.isfinite(p).all()
        base, means, sham, estimate = (p > .5).T
        rules = dict(manifest=base, means=means, real=estimate, real_only=estimate & ~means & ~base & ~sham,
                     means_and_uncertainty=estimate & means & ~base)
        changes.append(rules)
        scores = p[:n][known]
        results[tag] = dict(brier=dict(zip(MODES, np.square(scores - wrong[known, None]).mean(0).tolist())),
                            actions={k: evaluate(v) for k, v in rules.items()})
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, parent=parent, score=p, **rules)
        print(tag, results[tag]['brier'], results[tag]['actions']['real_only'], flush=True)
    repeated = {name: np.count_nonzero([m[name] for m in changes], axis=0) >= 2 for name in changes[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611, splits=results, repeated={k: evaluate(v) for k, v in repeated.items()},
        method='Each risk estimate uses three equally constructed learners that each train on a distinct '
               'bank of eligible orders. The fourth bank is omitted from each query, including calibration '
               'rows, so no raw class prediction sees its own order. Learner disagreement is compared '
               'against its mean opinions and against dispersion vectors permuted at similar risk and '
               'within the same decision direction. Three outer booking partitions exclude the later '
               'labels before any fitting. The fixed archived incumbent and its confidence were developed '
               'with earlier comparisons on these same passengers.'), indent=2) + '\n')
    print({k: evaluate(v) for k, v in repeated.items()}, flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
