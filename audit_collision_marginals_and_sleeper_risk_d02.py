"""Verify collision marginal constraints and test nested risk among G-deck sleepers."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from threadpoolctl import threadpool_limits

import learn_from_local_outcome_collisions_d02 as collision
from age_hazard_evidence_n29 import ART, FEES, ROOT
from audit_clean_action_complementarity_d02 import OUT as COVERAGE, verify
from learn_three_action_repair_policy_d02 import OUT as REFERENCES
from paired_view_interactions_n28 import matrices
from rebuild_reserved_order_models_d02 import TAGS
from scored_missing_receipts_d01 import load

OUT = ART / 'dec02_audit_collision_marginals_and_sleeper_risk'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/audit_collision_marginals_and_sleeper_risk_d02.json'
ARMS = ('reference_probability', 'additional_registration', 'tree_disagreement', 'registration_and_disagreement')


def ordered_packets(ids, y, group, reserved, folds):
    plans = {}
    n = len(y)
    for tag, fold in zip(TAGS, folds, strict=True):
        plans[tag] = []
        for k in range(5):
            train = np.flatnonzero(~reserved[:n] & (fold[:n] != k))
            query = np.flatnonzero(fold == k)
            with np.load(REFERENCES / f'{tag}_{k}_references.npz') as z:
                verify(z, ids=ids, train=train, query=query, y_train=y[train])
                bank, probabilities, requested = (z[key] for key in ('bank', 'train_scores', 'query_scores'))
            assert not reserved[train].any() and not np.isin(group[train], group[query]).any()
            for j in range(3):
                held = train[bank[train] == j]
                donor = [train[bank[train] == other] for other in range(3) if other != j]
                assert not np.isin(group[donor[0]], group[donor[1]]).any()
                assert not np.isin(group[np.concatenate(donor)], group[np.r_[held, query]]).any()
            plans[tag].append((train, query, bank, probabilities, requested))
    return plans


def independent_disagreement(first, second):
    return first + second - 2 * first * second


def check_marginals(views, group, y, donors, query):
    donor = np.concatenate(donors)
    parts = [((v - v[donor].mean(0)) / v[donor].std(0).clip(.18)).clip(-5, 5) / np.sqrt(v.shape[1])
             for v in views]
    metrics = (np.column_stack((parts[0], parts[2], parts[3])), np.column_stack(parts))
    report, features = [], []
    for metric in metrics:
        (left, dleft), (right, dright) = [collision.nearest_orders(metric, group, bank, query) for bank in donors]
        wa, wb = collision.weights(dleft), collision.weights(dright)
        ya, yb = y[left], y[right]
        opposing = ya[:, :, None] != yb[:, None, :]
        separation = np.square(metric[left, None, :] - metric[right[:, None, :], :]).sum(3)
        tight = ((dleft[:, -1] + dright[:, -1]) / 2).clip(.12)
        kernel = np.exp(-separation / tight[:, None, None])
        assert kernel.min() >= np.exp(-4.) - 1.e-10
        ordinary = independent_disagreement((wa * ya).sum(1), (wb * yb).sum(1))
        near = wa[:, :, None] * wb[:, None, :] * kernel
        near /= near.sum((1, 2))[:, None, None]
        unbalanced = (near * opposing).sum((1, 2)) - ordinary
        near_a, near_b = (near.sum(2) * ya).sum(1), (near.sum(1) * yb).sum(1)
        marginal_shift = independent_disagreement(near_a, near_b) - ordinary
        unbalanced_covariance = (near * opposing).sum((1, 2)) - independent_disagreement(near_a, near_b)
        np.testing.assert_allclose(unbalanced, marginal_shift + unbalanced_covariance, atol=1.e-12, rtol=0.)
        coupled = collision.preserve_marginals(kernel, wa, wb)
        balanced = (coupled * opposing).sum((1, 2)) - ordinary
        features.extend((balanced, balanced * ((wa * ya).sum(1) + (wb * yb).sum(1) - 1)))
        joint_true = (coupled * (ya[:, :, None] & yb[:, None, :])).sum((1, 2))
        np.testing.assert_allclose(balanced, -2 * (joint_true - (wa * ya).sum(1) * (wb * yb).sum(1)),
                                   atol=1.e-12, rtol=0.)
        error = max(np.max(np.abs(coupled.sum(2) - wa)), np.max(np.abs(coupled.sum(1) - wb)))
        ipf = kernel * wa[:, :, None] * wb[:, None, :]
        for _ in range(28):
            ipf *= (wa / ipf.sum(2))[:, :, None]
            ipf *= (wb / ipf.sum(1))[:, None, :]
        repair = np.abs(coupled - ipf).sum((1, 2))
        report.append(dict(query_count=len(query), affinity_minimum=float(kernel.min()), maximum_marginal_error=float(error),
                           maximum_correction_mass=float(repair.max()),
                           raw_rms=float(np.sqrt(np.mean(unbalanced**2))),
                           marginal_shift_rms=float(np.sqrt(np.mean(marginal_shift**2))),
                           raw_covariance_term_rms=float(np.sqrt(np.mean(unbalanced_covariance**2))),
                           fixed_marginal_rms=float(np.sqrt(np.mean(balanced**2))),
                           larger_marginal_shift_count=int((abs(marginal_shift) > abs(unbalanced_covariance) + 1.e-12).sum())))
    return report, np.column_stack(features)


def replay_actions(ids, y, parent, folds, known, later, target, residual):
    by_split = []
    n = len(y)
    for tag, fold in zip(TAGS, folds, strict=True):
        with np.load(collision.OUT / f'{tag}.npz') as z:
            verify(z, ids=ids, y=y, parent=parent, fold=fold)
            opposed = (z['scores'] >= .5) != parent[:, None]
            actions = dict(zip(collision.ARMS, opposed.T, strict=True))
            actions['collision_only'] = opposed[:, -1] & ~opposed[:, :-1].any(1)
            verify(z, **actions)
        by_split.append(actions)
    all_actions = {arm: np.count_nonzero([x[arm] for x in by_split], axis=0) >= 2 for arm in by_split[0]}
    with np.load(collision.OUT / 'actions.npz') as z:
        verify(z, ids=ids, y=y, parent=parent, **all_actions)
    wrong = y != parent[:n]
    scopes = dict(all=known, later=later, uncovered=known & residual[:n], low_sleeper=known & target[:n])
    return {key: {name: [int((mask[:n] & scope & wrong).sum()), int((mask[:n] & scope & ~wrong).sum())]
                  for name, scope in scopes.items()} | {'test': int(mask[n:].sum())} for key, mask in all_actions.items()}


def estimate_risk(plans, y, features, eligible, selection):
    scores = np.full((len(TAGS), len(eligible), len(ARMS)), np.nan)
    for i, tag in enumerate(TAGS):
        for train, query, _, train_base, query_base in plans[tag]:
            fit, ask = np.flatnonzero(selection[train]), np.flatnonzero(eligible[query])
            logits = logit(np.vstack([train_base, query_base]).clip(.002, .998))
            average = logits.mean(1, keepdims=True)
            difference = logits[:, 1] - logits[:, 0]
            contrast = np.column_stack((difference, abs(difference)))
            raw = features[np.r_[train, query]]
            arms = average, np.c_[average, raw], np.c_[average, contrast], np.c_[average, raw, contrast]
            for j, values in enumerate(arms):
                standard = (values - values[fit].mean(0)) / values[fit].std(0).clip(.1)
                model = LogisticRegression(C=.06, max_iter=300).fit(standard[fit], ~y[train[fit]])
                scores[i, query[ask], j] = model.predict_proba(standard[len(train) + ask])[:, 1]
    assert np.isfinite(scores[:, eligible]).all()
    return scores


def run():
    ids, y, parent, known, later, _, _, _ = load()
    n = len(y)
    raw = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{part}.csv', usecols=lambda col: col != 'Name')
                     for part in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(raw.PassengerId, ids)
    np.testing.assert_array_equal(raw.Transported.iloc[:n], y)
    group = raw.PassengerId.str[:4].astype(int).to_numpy()
    reserved = np.isin(group, group[:n][later]) | (np.arange(len(ids)) >= n)
    with np.load(REFERENCES / 'design.npz') as z:
        verify(z, ids=ids, y=y, group=group, reserved=reserved)
        folds = z['folds']
    plans = ordered_packets(ids, y, group, reserved, folds)
    with np.load(COVERAGE / 'aligned.npz') as z:
        verify(z, ids=ids, y=y, parent=parent, known=known, later=later)
        cohort = z['scope_uncovered_g_sleep_transport']
        residual = z['scope_uncovered']
        weak_g = cohort & (z['incumbent_support'] < .75) & np.r_[known, np.ones(len(ids) - n, bool)]
    views = matrices(raw.drop(columns='Transported'))
    visible_g = raw.Cabin.str.startswith('G/').fillna(False).to_numpy() & raw.CryoSleep.eq(True).to_numpy()
    visible_g &= ~raw[FEES].gt(0).any(axis=1).to_numpy()
    assert visible_g[cohort].all() and parent[cohort].all()
    features = np.column_stack((views[0], np.log1p(raw[FEES].isna().sum(axis=1)), views[3]))
    training, query, bank, _, reference = plans[TAGS[0]][4]
    groups = [training[bank[training] == b] for b in (1, 2)]
    pair_query = query[weak_g[query]]
    assert not np.isin(group[np.concatenate(groups)], group[pair_query]).any()
    marginal_check, contrast = check_marginals(views, group, y, groups, pair_query)
    cell = np.digitize(logit(reference[weak_g[query]].clip(.002, .998)).mean(1), [-2., -.8, 0., .8, 2.])
    shuffled, changes = collision.swap(contrast, cell, group[pair_query], 80054)
    for code in np.unique(cell):
        was, now = contrast[cell == code], shuffled[cell == code]
        np.testing.assert_array_equal(was[np.lexsort(was.T)], now[np.lexsort(now.T)])
    original_actions = replay_actions(ids, y, parent, folds, known, later, weak_g, residual)
    scores = {name: estimate_risk(plans, y, features, weak_g, selection)
              for name, selection in [('visible_g', visible_g), ('archived_g_cohort', cohort)]}
    result = {}
    early = known & ~reserved[:n]
    regions = dict(early=np.r_[early, np.zeros(len(ids) - n, bool)],
                   later=np.r_[later, np.zeros(len(ids) - n, bool)], test=np.arange(len(ids)) >= n)
    for domain, bank_scores in scores.items():
        result[domain] = {}
        for tag, probability in zip((*TAGS, 'pool'), [*bank_scores, bank_scores.mean(0)], strict=True):
            book = {}
            for area, available in regions.items():
                rows = np.flatnonzero(available & weak_g)
                book[area] = dict(passengers=len(rows), errors=int((~y[rows]).sum()) if area != 'test' else None,
                                  arms={})
                for arm, risk in zip(ARMS, probability[rows].T, strict=True):
                    action = risk >= .5
                    summary = dict(actions=int(action.sum()))
                    if area != 'test':
                        mistake = ~y[rows]
                        summary.update(fixed=int((action & mistake).sum()), harmed=int((action & ~mistake).sum()),
                                       average_precision=float(average_precision_score(mistake, risk)),
                                       log_loss=float(log_loss(mistake, risk)))
                    book[area]['arms'][arm] = summary
            result[domain][tag] = book

    report = dict(reference=59199611, holdout_plans=sum(len(packet) for packet in plans.values()),
                  inner_plans=sum(3 * len(packet) for packet in plans.values()),
                  fixed_marginal_test=marginal_check, placebo_rows_moved=changes,
                  original_repeated_actions=original_actions, sleeper_risk=result,
                  marginal_interpretation='The unbalanced contrast equals the change in independent disagreement '
                  'at the reweighted marginals plus minus twice the reweighted cross-donor outcome covariance. '
                  'Balanced pairing preserves each original weighted donor probability and isolates the covariance. '
                  'The matched-placebo swap preserves the empirical joint vector of four collision features within '
                  'each coarse profile and reference-margin cell. It need not preserve each cell’s conditional '
                  'association with local prevalences, support or distances. It moves already-computed features '
                  'between bookings, so it tests predictive value and does not reproduce a query-level coupling.',
                  risk_method='Estimate error risk from G-deck sleepers with no positive receipt. Compare the average '
                  'of two separate nested reference logits to adding registration, missing receipt count and '
                  'companion features, the signed and absolute difference of the logits, or both. The primary '
                  'training population uses only observable entry criteria. The secondary fit uses the historically '
                  'uncovered cohort for sensitivity. All models learn only earlier bookings and each early prediction '
                  'excludes its outer query group at both layers. The report scores the pre-existing target cohort '
                  'with clean agreement below .75, and uses .5 for hard changes. The same later labels evaluate all '
                  'three runs. The historical cohort selection is retrospective.')
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'aligned.npz', ids=ids, y=y, parent=parent, early=early, later=later, weak_g=weak_g, **scores)
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    print(report['fixed_marginal_test'])
    print(report['sleeper_risk']['visible_g']['pool'])


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
