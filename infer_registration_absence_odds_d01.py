"""Assess whether missing registrations carry predictive evidence after removing the field."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from complete_joint_manifest_fields_d01 import CATEGORICAL, features, manifest
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT = ART / 'dec01_infer_registration_absence_odds'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/infer_registration_absence_odds_d01.json'
TAGS = ('registration-absence-16703', 'registration-absence-84509', 'contiguous')
REPLICATION = ('registration-absence-22853', 'registration-absence-62743')
FIELDS = {
    'home_planet': (0,),
    'cryo_sleep': (1,),
    'destination': (2,),
    'vip': (3,),
    'cabin': (4, 5, 7),
    'age': (6,),
}
MODES = ('native', 'omitted', 'selection_main', 'selection_interaction', 'permuted')


def odds_adjustments(profile, observed, labels, calibration, query, seed):
    """Learn selection probabilities conditional on the observed and proposed labels."""
    training = profile[calibration]
    mean, scale = training.mean(0), training.std(0).clip(.15)
    x = ((profile - mean) / scale).clip(-5, 5)
    # Predict the missingness process, never the unobserved field itself.
    # An additive outcome coefficient is the small-sample control. Allow a
    # shrunken outcome effect on contextual features in the second estimator.
    def encode(values, outcome, interaction):
        result = np.column_stack([values, outcome])
        if interaction:
            result = np.column_stack([result, .35 * values * outcome[:, None]])
        return result

    shuffled = labels[calibration].copy()
    rng = np.random.default_rng(seed)
    # Permute labels separately by party size and any recorded expenditure.
    # This preserves outcome prevalence in those broad, directly visible strata.
    cells = 2 * (profile[calibration, 0] > 0) + (profile[calibration, 1] > 0)
    for code in np.unique(cells):
        member = np.flatnonzero(cells == code)
        shuffled[member] = rng.permutation(shuffled[member])

    result = []
    for interaction, outcome in ((False, labels[calibration]), (True, labels[calibration]), (True, shuffled)):
        model = LogisticRegression(C=.09, max_iter=350)
        model.fit(encode(x[calibration], outcome, interaction), ~observed[calibration])
        probs = [model.predict_proba(encode(x[query], np.full(len(query), c), interaction))[:, 1]
                 for c in (False, True)]
        # Bayes update: odds after observing absence = prior odds times the
        # ratio of absence probabilities under the two outcome hypotheses.
        result.append(np.log(probs[1].clip(1e-5)) - np.log(probs[0].clip(1e-5)))
    return np.column_stack(result)


def score_fold(raw, levels, companion, groups, target, train, query, seed):
    assert not np.isin(groups[train], groups[query]).any()
    native_features = features(raw, levels, companion)
    native = boost().fit(native_features[train], target[train])
    base = logit(native.predict_proba(native_features[query])[:, 1].clip(.001, .999))
    values = np.full((len(query), len(FIELDS), len(MODES)), np.nan)

    size = pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy()
    pay = (raw[:, -5:] > 0).any(1)
    for j, columns in enumerate(FIELDS.values()):
        missing = np.isnan(raw[:, columns]).any(1)
        use = np.flatnonzero(missing[query])
        if not len(use):
            continue
        masked = raw.copy()
        masked[:, columns] = np.nan
        assert np.isnan(masked[:, columns]).all()
        contextual = features(masked, levels, companion)
        # The analyst can see observed age, zero-billing, missing charges,
        # route, occupancy, and cabin. The field under study is always blank.
        active_categories = [masked[:, k] == c for k in range(len(CATEGORICAL)) for c in range(levels[k])]
        num = np.column_stack([np.nan_to_num(masked[:, 6], nan=28.) / 40,
                               np.nan_to_num(masked[:, 7], nan=-1.) / 1000,
                               np.nansum(masked[:, -5:], axis=1) / 16])
        phenotype = np.column_stack([size-1, pay, *active_categories, num,
                                     np.isnan(masked[:, -5:]).sum(1),
                                     (masked[:, -5:] > 0).sum(1), np.isnan(masked).sum(1)])
        q = query[use]
        classifier = boost().fit(contextual[train], target[train])
        prior = logit(classifier.predict_proba(contextual[q])[:, 1].clip(.001, .999))
        shifts = odds_adjustments(phenotype, ~missing, target, train, q, seed + j)
        values[use, j] = np.column_stack([base[use], prior, prior[:, None] + shifts])
    return values


def run():
    ids, y, parent, known, later, common, quiet, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / filename) for filename in ('train.csv', 'test.csv')],
                      ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    groups = frame.PassengerId.str[:4].astype(int).to_numpy()
    raw, levels = manifest(frame)
    companion = matrices(frame)[-1]
    fields_missing = np.column_stack([np.isnan(raw[:, columns]).any(1) for columns in FIELDS.values()])
    only_registration = fields_missing.any(1) & np.isfinite(raw[:, -5:]).all(1)
    early = ~np.isin(groups[:n], np.unique(groups[:n][later]))
    wrong = y != parent[:n]
    regions = dict(all=known, common=known & common[:n], persistent=known & quiet[:n], later=later)
    def stats(mask):
        return {name: count(mask[:n], scope, wrong) for name, scope in regions.items()} | {
            'test': int(mask[n:].sum())}

    outcomes = {}
    masks = []
    OUT.mkdir(exist_ok=True)
    for tag in TAGS + REPLICATION:
        width = 6 if tag in REPLICATION else 4
        fold = groups * width // (groups.max()+1) if tag == 'contiguous' else allocation(groups, tag, width)
        probabilities = np.full((len(ids), len(FIELDS), len(MODES)), np.nan)
        for k in range(width):
            t = np.flatnonzero((fold[:n] != k) & early)
            q = np.flatnonzero((fold == k) & only_registration)
            probabilities[q] = score_fold(raw, levels, companion, groups, y, t, q, 59831+k)
        complete = np.isfinite(probabilities[:, :, 0])
        np.testing.assert_array_equal(complete, only_registration[:, None] & fields_missing)
        assert np.isfinite(probabilities[complete]).all()
        score = np.nansum(probabilities, axis=1) / np.maximum(complete.sum(1), 1)[:, None]
        raw_call, omitted, additive, contextual, sham = ((score >= 0) != parent[:, None]).T
        actions = dict(main=only_registration & additive,
                       interaction=only_registration & contextual,
                       distinct=only_registration & contextual & ~additive & ~raw_call & ~omitted & ~sham,
                       mechanism=only_registration & contextual & additive & ~raw_call & ~omitted & ~sham)
        masks.append(actions)
        assessed = known & only_registration[:n]
        outcomes[tag] = dict(correct=[int(((score[:n, j] >= 0) == y)[assessed].sum())
                                      for j in range(len(MODES))],
                             actions={name: stats(mask) for name, mask in actions.items()})
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, score=score, fold=fold, **actions)
    initial = {name: np.stack([m[name] for m in masks[:3]]).sum(0) >= 2 for name in masks[0]}
    stable = {name: np.stack([m[name] for m in masks]).sum(0) >= 3 for name in masks[0]}
    confirmed = {name: initial[name] & np.stack([m[name] for m in masks[3:]]).any(0) for name in masks[0]}
    outcomes['repeated'] = {name: stats(mask) for name, mask in initial.items()}
    outcomes['five_partitions'] = {name: stats(mask) for name, mask in stable.items()}
    outcomes['initial_confirmed'] = {name: stats(mask) for name, mask in confirmed.items()}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **stable)
    REPORT.write_text(json.dumps(dict(
        reference=59199611, fields=list(FIELDS), modes=MODES, results=outcomes,
        population=stats(only_registration), population_by_field={
            name: stats(only_registration & fields_missing[:, j]) for j, name in enumerate(FIELDS)},
        method='Avoid imputing registration categories. For each absent field fit an all-booking outcome '
               'predictor on the remaining covariates, and estimate a separate probability that the field '
               'is absent under each hypothetical outcome. Compare no adjustment, additive and contextual '
               'selection mechanisms, and shuffled training labels within party-size and spending strata. '
               'Exclude any bill-missing passenger from actions. Train only on other bookings and exclude '
               'all later orders. On multiple registration omissions average log-odds over available predictions. '
               'Check the original three four-way partitions with two fresh six-way partitions. '
               'Counts in population describe baseline errors and correct predictions.'
    ), indent=2)+'\n')
    print(outcomes['repeated'], flush=True)
    print(outcomes['five_partitions'], flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
