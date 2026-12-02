"""Compare frozen correction coverage and evaluate learned routing on reserved bookings."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT = ART / 'dec02_route_archived_corrections'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/route_archived_corrections_on_later_bookings_d02.json'
SOURCES = (
    ('neighbor', 'dec02_cross_view_passenger_graph', 'actual_second_hop', 'distinct'),
    ('neighbor', 'dec02_learn_ordered_manifest_convolutions', 'ordered', 'distinct'),
    ('neighbor', 'dec01_estimate_directional_booking_context', 'real', 'real_only'),
    ('neighbor', 'dec01_learn_cross_view_retrieval_residuals', 'separate', 'separate_only'),
    ('receipt', 'dec02_condition_receipt_encoder_on_manifest', 'conditioned', 'distinct'),
    ('receipt', 'dec02_fit_joint_hurdle_with_partial_amounts', 'joint', 'only_dependence'),
    ('receipt', 'dec02_score_full_tuple_mixtures', 'mixture', 'distinct'),
    ('receipt', 'dec02_score_joint_manifest_blocks', 'joint', 'fitted_blocks_only'),
    ('receipt', 'dec01_learn_receipt_token_relations', 'linked', 'linked_only'),
    ('receipt', 'dec01_constrain_receipt_allocation_at_fixed_budget', 'ordered', 'unique_order'),
    ('receipt', 'dec01_integrate_conditional_bill_distributions', 'conditional', 'unique'),
    ('behavior', 'dec01_orthogonalize_sleep_and_spending', 'partial', 'two_adjustments'),
    ('behavior', 'dec01_marginalize_joint_behavior_states', 'joint', 'joint_only'),
    ('behavior', 'dec01_infer_registration_absence_odds', 'interaction', 'distinct'),
    ('objective', 'dec02_value_training_cohorts_by_finite_perturbations', 'real', 'distinct'),
    ('objective', 'dec01_boost_accuracy_with_cohort_constraints', 'real', 'real_only'),
    ('objective', 'dec01_train_accuracy_with_cohort_constraints', 'constrained', 'constrained_only'),
    ('objective', 'dec01_train_manifest_mixture_likelihood', 'mixture', 'mixture_only'),
    ('objective', 'dec01_compare_matched_error_pairs_with_context', 'contextual', 'contextual_only'),
    ('interaction', 'dec01_transfer_aligned_booking_gradients', 'projected', 'added_projection'),
    ('interaction', 'dec01_transfer_companion_targets_to_solo', 'observed', 'real_only'),
    ('interaction', 'dec01_train_booking_fields_for_accuracy', 'joint_accuracy', 'accuracy_and_edges'),
    ('interaction', 'dec01_measure_peer_charge_covariance', 'coupled', 'only_real'),
    ('readout', 'dec01_boost_residual_projections', 'adaptive', 'adaptive_only'),
    ('readout', 'dec01_solo_variance_components', 'adaptive', 'adaptive_only'),
    ('readout', 'dec01_calibrate_disjoint_model_uncertainty', 'real', 'real_only'),
    ('readout', 'dec01_sparse_manifest_kernels', 'sparse', 'sparse_only'),
    ('readout', 'dec01_distill_disagreement_between_manifest_views', 'independent', 'calibration_specific'),
)


def correction_bank(ids, y, parent):
    groups, full, distinct, provenance = [], [], [], []
    for kind, source, candidate, extra in SOURCES:
        path = ART / source / 'actions.npz'
        if not path.exists():
            path = path.with_name('aligned.npz')
        with np.load(path) as saved:
            for key, expected in (('ids', ids), ('y', y), ('parent', parent)):
                np.testing.assert_array_equal(saved[key], expected, err_msg=source)
            primary, beyond = saved[candidate], saved[extra]
        assert primary.dtype == beyond.dtype == bool and primary.shape == beyond.shape == ids.shape, source
        assert not (beyond & ~primary).any(), source
        groups.append(kind)
        full.append(primary)
        distinct.append(beyond)
        provenance.append(dict(approach=kind, path=str(path.relative_to(ROOT)), full=candidate, beyond_controls=extra))
    return np.asarray(groups), np.column_stack(full), np.column_stack(distinct), provenance


def relation_summary(categories, full, distinct):
    channels = []
    for kind in np.unique(categories):
        by_category = categories == kind
        channels.extend([full[:, by_category].mean(1), distinct[:, by_category].mean(1),
                         full[:, by_category].any(1), distinct[:, by_category].any(1)])
    return np.column_stack(channels)


def route_probability(designs, wrong, eligible, fitting, partitions):
    queries = np.flatnonzero(eligible)
    scores = {}
    fits = (fitting, fitting & (partitions == 0), fitting & (partitions == 1))
    for name, features in designs.items():
        alternatives = np.zeros((3, len(features)), float)
        for k, rows in enumerate(fits):
            train, query = features[:len(wrong)][rows], features[queries]
            if name == 'tree_with_corrections':
                model = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=9, l2_regularization=18,
                                                        min_samples_leaf=55, learning_rate=.055)
            else:
                mean, scale = train.mean(0), train.std(0).clip(.20)
                train, query = (train - mean) / scale, (query - mean) / scale
                model = LogisticRegression(C=.055, solver='lbfgs', max_iter=350)
            model.fit(train, wrong[rows])
            alternatives[k, queries] = model.predict_proba(query)[:, 1]
        scores[name] = alternatives
    return scores, [int(rows.sum()) for rows in fits]


def uncertainty(group, later, changes, wrong):
    _, bookings = np.unique(group[later], return_inverse=True)
    difference = (changes[later] * np.where(wrong[later], 1, -1)).astype(float)
    totals = np.bincount(bookings, weights=difference)
    rng = np.random.default_rng(18027)
    draws = totals[rng.integers(len(totals), size=(2500, len(totals)))].sum(1)
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(point=int(difference.sum()), sampling_interval=[float(lo), float(hi)], bookings=len(totals))


def run():
    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    wrong = parent[:n] != y
    categories, full, distinct, sources = correction_bank(ids, y, parent)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{part}.csv', usecols=lambda field: field != 'Name')
                       for part in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(y, frame.Transported.iloc[:n])
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    reserved_orders = np.isin(group[:n], group[:n][later])
    early = known & ~reserved_orders
    solo = np.bincount(group)[group] == 1
    observed = frame[FEES].gt(0).to_numpy()
    awake = frame.CryoSleep.eq(False).to_numpy()
    sleep = frame.CryoSleep.eq(True).to_numpy()
    mixed = observed[:, [1, 2]].any(1) & observed[:, [0, 3, 4]].any(1)
    no_charge = ~observed.any(1)
    scopes = dict(known=known, early=early, later=later, common=known & common[:n],
                  persistent=known & persistent[:n], later_common=later & common[:n],
                  later_persistent=later & persistent[:n])
    for key, mask in dict(solo_awake_mixed=solo & awake & mixed, solo_sleep_zero=solo & sleep & no_charge,
                          companions=~solo, other_solos=solo & ~(awake & mixed) & ~(sleep & no_charge)).items():
        scopes[f'common_{key}'] = known & common[:n] & mask[:n]
        scopes[f'persistent_{key}'] = known & persistent[:n] & mask[:n]
    assert (wrong & scopes['common']).sum() == 1281 and (wrong & scopes['persistent']).sum() == 623

    def measure(changes):
        return {key: count(changes[:n], scope, wrong) for key, scope in scopes.items()} | {'test': int(changes[n:].sum())}

    inventory = {}
    for label, bank in [('full', full), ('beyond_controls', distinct)]:
        votes = bank.sum(1)
        course = np.column_stack([bank[:, categories == category].any(1) for category in np.unique(categories)]).sum(1)
        inventory[label] = dict(number_of_models={str(v): measure(votes >= v) for v in (1, 2, 3, 5)},
                                number_of_approaches={str(v): measure(course >= v) for v in (1, 2, 3, 4)},
                                per_approach={kind: measure(bank[:, categories == kind].any(1)) for kind in np.unique(categories)})

    coverage = full.any(1)
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as z:
        np.testing.assert_array_equal(z['ids'], ids)
        margin = z['conf'].clip(0, 7)
    raw = np.column_stack((parent, margin / 4, expit(margin) - .5, *matrices(frame)))
    summary = relation_summary(categories, full, distinct)
    joined = np.column_stack((raw, summary, full, distinct))
    designs = dict(raw=raw, votes_only=np.column_stack((parent, margin / 4, summary, full, distinct)),
                   raw_and_summary=np.column_stack((raw, summary)), raw_and_sources=joined, tree_with_corrections=joined)
    partitions = allocation(group[:n], 'archived-correction-held-fit-57331', 2)
    fitting = early & coverage[:n]
    assert not np.isin(group[:n][fitting], group[:n][later]).any()
    scores, fit_sizes = route_probability(designs, wrong, coverage, fitting, partitions)
    actions = dict(any=coverage, at_least_two=full.sum(1) >= 2,
                   at_least_two_distinct=distinct.sum(1) >= 2)
    for name, probabilities in scores.items():
        actions[name] = probabilities[0] >= .5
        actions[f'{name}_replicated'] = (probabilities >= .5).all(0)
    actions['extra_sources_vs_raw'] = actions['raw_and_sources_replicated'] & ~actions['raw_replicated']
    actions['tree_and_linear'] = actions['raw_and_sources_replicated'] & actions['tree_with_corrections_replicated']
    assert all(not (flag & ~coverage).any() for flag in actions.values())
    reserved_metrics = {}
    supported = later & coverage[:n]
    for name, p in scores.items():
        pred = p[0, :n][supported].clip(.00001, .99999)
        target = wrong[supported]
        reserved_metrics[name] = dict(covered=int(supported.sum()), brier=float(np.mean((pred - target)**2)),
                                      log_loss=float(np.mean(-np.where(target, np.log(pred), np.log1p(-pred)))))
    local_baseline = int((known & ~wrong).sum())
    needed = int(np.floor(.85 * known.sum()) + 1 - local_baseline)
    population = {key: {'errors': int((mask & wrong).sum()), 'correct': int((mask & ~wrong).sum())}
                  for key, mask in scopes.items()}
    comparison = {name: dict(measure(mask), later_uncertainty=uncertainty(group[:n], later, mask[:n], wrong))
                  for name, mask in actions.items()}
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'actions.npz', ids=ids, y=y, parent=parent, full=full, distinct=distinct, **actions)
    np.savez_compressed(OUT/'scores.npz', ids=ids, **scores)
    report = dict(reference=59199611, local_correct=local_baseline, local_rows=int(known.sum()),
                  extra_correct_for_strict_85=needed, source_count=len(sources), sources=sources, population=population,
                  frozen_coverage=inventory, earliest_fit_rows=fit_sizes, reserved_metrics=reserved_metrics, routing=comparison,
                  method='Align frozen repeated changes from 28 fits or architectures to the exact public winner. '
                         'Ceilings with true outcomes are descriptive and apply to these frozen hard changes only. '
                         'Meta models learn error odds among candidate changes from early bookings. A linear model uses '
                         'raw profile alone, named vote aggregates, individual votes, or combinations, and a shallow '
                         'boosting comparison uses all available inputs. Fit on all early records and separately on each '
                         'half split by booking, then apply identical frozen decision rules to later orders and test. '
                         'Known-scope routing counts are descriptive because those predictions may include fit cases. '
                         'The archived competition reference and source families have prior development history with '
                         'the local data, including earlier aggregate results on later orders. Later estimates exclude '
                         'later bookings from these fits and do not constitute a fresh test set. In particular the '
                         'early base scores can come from smaller cross-fit training sets than scores on later and '
                         'evaluation rows. Intervals resample entire later bookings with fitted models fixed.')
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    for label, bank in inventory.items():
        for scope in ('known', 'common', 'persistent', 'later'):
            print(label, scope, population[scope]['errors'],
                  [bank['number_of_models'][str(k)][scope] for k in (1, 2, 3, 5)], flush=True)
    for name, result in comparison.items():
        print(name, 'later', result['later'], 'persistent', result['later_persistent'], 'test', result['test'],
              'interval', result['later_uncertainty']['sampling_interval'], flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
