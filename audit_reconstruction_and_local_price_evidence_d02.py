"""Audit protection, source-specific repairs and local receipt prices on held bookings."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss

import protect_outcome_training_during_manifest_reconstruction_d02 as reconstruction
from isolate_receipt_assignment_by_exact_permutations_d02 import allocations
from transfer_berth_fields_across_passenger_groups_d02 import REPORT as BERTH_REPORT, locations
from age_hazard_evidence_n29 import ART, FEES, ROOT
from audit_clean_action_complementarity_d02 import OUT as CLEAN_AUDIT, verify
from blind_neural_kernel_benchmark_d01 import allocation
from paired_view_interactions_n28 import matrices
from rebuild_reserved_order_models_d02 import OUT as CLEAN
from route_archived_corrections_on_later_bookings_d02 import OUT as HISTORY
from scored_missing_receipts_d01 import load

OUT = ART / 'dec02_audit_reconstruction_and_local_price_evidence'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/audit_reconstruction_and_local_price_evidence_d02.json'
SOURCES = {
    'berth': ('dec02_transfer_berth_fields', '.npz', 'probabilities', {'shared_only': (4, (0, 1, 2, 3))}),
    'receipt': ('dec02_exact_receipt_permutations', '_aligned.npz', 'probabilities',
                {'exact_only': (5, (0, 1, 2, 3, 4)), 'blend_only': (7, (6, 8))}),
    'path': ('dec02_matched_opposite_passenger_paths', '_aligned.npz', 'probabilities',
             {'match_only': (3, (0, 1, 2)), 'blend_only': (5, (4, 6))}),
    'reconstruction': (reconstruction.OUT.name, '_aligned.npz', 'probability',
                       {'protected_only': (4, (0, 1, 2, 3)), 'blend_only': (6, (5, 7))}),
}
THRESHOLDS = (.2, .25, .3, .5)


def projection_example():
    outcome = np.array([1., 1.])
    reconstruction_gradient = np.array([1., -3.])
    dot = outcome @ reconstruction_gradient
    projected = reconstruction_gradient - min(dot, 0.) / (outcome @ outcome) * outcome
    np.testing.assert_allclose(outcome @ projected, 0.)
    combined = outcome + .55 * projected
    rescaled = np.array([.01, 1.]) * combined
    assert outcome @ combined > 0 and outcome @ rescaled < 0
    return dict(outcome=outcome.tolist(), auxiliary=reconstruction_gradient.tolist(),
                projected_auxiliary=projected.tolist(), raw_loss_direction=float(-outcome @ combined),
                diagonal_rescaled_loss_direction=float(-outcome @ rescaled))


def projection_replay(ids, y, parent, group, reserved, folds):
    n = len(y)
    with np.load(reconstruction.OUT / 'design.npz') as z:
        verify(z, ids=ids, y=y, group=group, reserve=reserved, folds=folds)
        strata = z['strata']
    comparisons = {}
    excluded = {}
    threshold_crossings = {}
    for index, (tag, fold) in enumerate(zip(reconstruction.TAGS, folds, strict=True)):
        rows_checked = []
        for k in range(5):
            train = np.flatnonzero(~reserved[:n] & (fold[:n] != k))
            query = np.flatnonzero(fold == k)
            assert not reserved[train].any() and not np.isin(group[train], group[query]).any()
            donor = reconstruction.permuted_targets(group, strata, train, 62561 + 31 * index + k + 31)[:, train]
            with np.load(reconstruction.OUT / f'{tag}_{k}_reconstruction_plan.npz') as z:
                verify(z, training=train, query=query, donor=donor)
            rows_checked.append(dict(fold=k, train=len(train), query=len(query), shuffled=(donor != train).sum(1).tolist()))
        excluded[tag] = rows_checked
        with np.load(reconstruction.OUT / f'{tag}.npz') as raw, np.load(CLEAN / f'{tag}.npz') as base:
            verify(raw, ids=ids, y=y, fold=fold)
            verify(base, fold=fold)
            score, stack = raw['probability'], base['probability'][:, 1]
            fits = json.loads(str(raw['fits']))
        reconstructed = np.column_stack((score, stack, .65 * stack + .35 * score[:, 4], .65 * stack + .35 * score[:, 3]))
        with np.load(reconstruction.OUT / f'{tag}_aligned.npz') as z:
            verify(z, ids=ids, y=y, parent=parent, probability=reconstructed)
        comparisons[tag] = {}
        for mode, plain, protected in [('shuffled', 1, 3), ('real', 2, 4)]:
            delta = np.abs(score[:, plain] - score[:, protected])
            changed = (score[:, plain] >= .5) != (score[:, protected] >= .5)
            threshold_crossings[f'{tag}_{mode}'] = changed
            recorded = [item['approaches'][f'protected_{mode}']['projection_fraction'] for item in fits]
            comparisons[tag][mode] = dict(exactly_equal=int((delta == 0).sum()), mean_absolute=float(delta.mean()),
                                          maximum_absolute=float(delta.max()), changed_classifications=int(changed.sum()),
                                          test_changes=int(changed[n:].sum()), projection_frequency=recorded)
    return dict(probabilities=comparisons, split_plans=excluded, worked_projection_example=projection_example(),
                math='Let a be the shared outcome gradient and b the shared reconstruction gradient. The code uses '
                'b − min(a·b, 0) a / max(||a||², 1e−12), which removes the conflicting Euclidean component unless '
                'the tiny denominator is clipped. Only the '
                'shared encoder is projected. Separate heads receive their own loss gradients. The guarantee is '
                'first-order for the raw gradient vector. AdamW momentum, coordinate scaling and weight decay do not '
                'guarantee a decrease of the outcome loss after each actual update.',
                scope='Same booking members are allowed in label-free peer input. The stored plans exclude the '
                'entire held booking from supervised and auxiliary fitting.'), threshold_crossings


def check_path_pairs(ids, y, group, reserved, folds):
    path = ART / SOURCES['path'][0]
    n = len(y)
    with np.load(path / 'design.npz') as z:
        verify(z, ids=ids, y=y, group=group, reserved=reserved, folds=folds)
        stratum = z['stratum']
    outcome = {}
    for tag, fold in zip(reconstruction.TAGS, folds, strict=True):
        counts = []
        for k in range(5):
            train = np.flatnonzero(~reserved[:n] & (fold[:n] != k))
            query = np.flatnonzero(fold == k)
            with np.load(path / f'{tag}_{k}_pairing.npz') as z:
                verify(z, train=train, query=query)
                true, placebo = z['true'], z['placebo']
            for pairing in (true, placebo):
                left, right = pairing.T
                assert np.isin(pairing, train).all() and len(np.unique(pairing)) == pairing.size
                assert (~y[left] & y[right] & (group[left] != group[right]) & (stratum[left] == stratum[right])).all()
            np.testing.assert_array_equal(np.sort(true, axis=0), np.sort(placebo, axis=0))
            counts.append(len(true))
        outcome[tag] = counts
    return outcome


def check_input_controls(frame, ids, y, group, reserved, folds):
    fields = frame.drop(columns='Transported')
    _, _, relative, _, _, _ = locations(fields, group)
    quarter = np.where(np.isfinite(relative), np.minimum(3, (np.nan_to_num(relative) * 4).astype(int)), -1)
    berth = json.loads(BERTH_REPORT.read_text())['partitions']['berth_contiguous']['fitting']
    n = len(y)
    counts = []
    for k in range(4):
        available = np.flatnonzero(~reserved[:n] & (folds[2, :n] != k))
        removed = int(np.isin(group[available], group[quarter == k]).sum())
        recorded = [fit['guard_band_removed'] for fit in berth if fit['fold'] == k]
        assert recorded == [removed] * 4
        counts.append(removed)
    compact, cell, offsets, sizes = allocations(fields[FEES].to_numpy())
    path = ART / SOURCES['receipt'][0]
    with np.load(path / 'design.npz') as z:
        verify(z, ids=ids, y=y, group=group, reserved=reserved, folds=folds,
               flat=compact, cell=cell, offsets=offsets, sizes=sizes)
    return dict(quarter_exclusions=counts, receipt_permutations=int(len(compact)))


def replay_sources(ids, y, parent):
    output = {}
    for family, (folder, suffix, key, rules) in SOURCES.items():
        path = ART / folder
        by_rule = {name: [] for name in rules}
        for tag in reconstruction.TAGS:
            with np.load(path / f'{tag}{suffix}') as z:
                verify(z, ids=ids, y=y, parent=parent)
                moves = (z[key] >= .5) != parent[:, None]
                for name, (source, controls) in rules.items():
                    eligible = moves[:, source] & ~moves[:, controls].any(1)
                    verify(z, **{name: eligible})
                    by_rule[name].append(eligible)
        with np.load(path / 'actions.npz') as z:
            verify(z, ids=ids, y=y, parent=parent)
            for name, masks in by_rule.items():
                result = np.stack(masks).sum(0) >= 2
                verify(z, **{name: result})
                output[f'{family}_{name}'] = result
    return output


def local_price_features(amounts, group, in_f, donor, query):
    donor = donor[in_f[donor]]
    local = np.zeros((len(query), len(FEES)))
    distant = np.zeros_like(local)
    for row, q in enumerate(query):
        distance = np.abs(group[donor] - group[q])
        nearby, remote = (distance > 0) & (distance <= 650), distance > 650
        for item, amount in enumerate(amounts[q]):
            if amount > 0:
                difference = amounts[donor, item] - amount
                window, exact = np.abs(difference) <= 25, difference == 0
                for estimates, eligible in ((local, nearby), (distant, remote)):
                    hits = np.count_nonzero(exact & eligible)
                    observed = np.count_nonzero(window & eligible)
                    estimates[row, item] = np.log((.35 + hits) / (1 + observed))
    return local, distant


def test_prices(frame, ids, y, parent, known, later, group, reserved):
    n = len(y)
    with np.load(CLEAN_AUDIT / 'aligned.npz') as audit:
        verify(audit, ids=ids, y=y, parent=parent, known=known, later=later)
        confidence = audit['incumbent_support']
        eligible = audit['scope_uncovered_f_mixed_stay'] & (confidence >= .75)
    wrong = y != parent[:n]
    early_rows = np.flatnonzero(~reserved[:n])
    eligible_early = np.flatnonzero(known & eligible[:n] & ~reserved[:n])
    ask = np.flatnonzero(eligible & np.r_[later, np.ones(len(ids) - n, bool)])
    data = frame.drop(columns='Transported')
    ref = np.column_stack((confidence, *matrices(data)))
    amounts = data[FEES].to_numpy()
    in_f = data.Cabin.str.split('/').str[0].eq('F').to_numpy()
    modes = ('raw', 'remote_price', 'local_minus_remote_price')

    def scores(train, query, donor):
        assert not reserved[donor].any() and not reserved[train].any()
        assert not np.isin(group[np.r_[train, donor]], group[query]).any()
        requested = np.r_[train, query]
        near, far = local_price_features(amounts, group, in_f, donor, requested)
        x = ref[requested]
        arms = [x, np.column_stack((x, far)), np.column_stack((x, far, near - far))]
        output = []
        for values in arms:
            standard = (values - values[:len(train)].mean(0)) / values[:len(train)].std(0).clip(.1)
            model = LogisticRegression(C=.035, max_iter=300).fit(standard[:len(train)], wrong[train])
            output.append(model.predict_proba(standard[len(train):])[:, 1])
        return np.column_stack(output)

    probability = np.full((len(ids), len(modes)), np.nan)
    fold = allocation(group, 'cross-view-graph-16447', 4)
    for k in range(4):
        held = fold[eligible_early] == k
        probability[eligible_early[held]] = scores(eligible_early[~held], eligible_early[held],
                                                   early_rows[fold[early_rows] != k])
    probability[ask] = scores(eligible_early, ask, early_rows)
    result = {}
    for key, rows in [('early', eligible_early), ('later', ask[ask < n]), ('test', ask[ask >= n])]:
        result[key] = dict(rows=len(rows), parent_errors=int(wrong[rows].sum()) if key != 'test' else None, arms={})
        for mode, prob in zip(modes, probability[rows].T, strict=True):
            counts = {str(cut): int((prob >= cut).sum()) for cut in THRESHOLDS}
            current = dict(selected=counts)
            if key != 'test':
                outcome = wrong[rows]
                current.update(average_precision=float(average_precision_score(outcome, prob)),
                               log_loss=float(log_loss(outcome, prob)),
                               errors_detected={str(cut): int(((prob >= cut) & outcome).sum()) for cut in THRESHOLDS})
            result[key]['arms'][mode] = current
        base, _, local = probability[rows].T
        result[key]['only_local'] = {}
        for cut in THRESHOLDS:
            added = (local >= cut) & (base < cut)
            result[key]['only_local'][str(cut)] = dict(rows=int(added.sum()),
                parent_errors=int((added & wrong[rows]).sum()) if key != 'test' else None)
    return result, probability


def run():
    ids, y, parent, known, later, _, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{part}.csv', usecols=lambda c: c != 'Name')
                       for part in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    np.testing.assert_array_equal(frame.Transported.iloc[:n], y)
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    reserved = np.isin(group, group[:n][later]) | (np.arange(len(ids)) >= n)
    with np.load(CLEAN / 'design.npz') as z:
        verify(z, ids=ids, y=y, group=group, reserved=reserved)
        folds = z['folds']
    replay, crossings = projection_replay(ids, y, parent, group, reserved, folds)
    with np.load(HISTORY / 'actions.npz') as z:
        verify(z, ids=ids, y=y, parent=parent)
        residual = persistent & ~z['full'].any(1)
    wrong = y != parent[:n]
    assert (residual[:n] & known & wrong).sum() == 482
    actions = replay_sources(ids, y, parent)
    pairs = check_path_pairs(ids, y, group, reserved, folds)
    controls = check_input_controls(frame, ids, y, group, reserved, folds)
    votes = np.column_stack(list(actions.values())).sum(1)
    early = known & ~reserved[:n]

    def count(action):
        def section(scope):
            active = action & scope
            return {key: [int((active[:n] & obs & wrong).sum()), int((active[:n] & obs & ~wrong).sum())]
                    for key, obs in [('all', known), ('early', early), ('later', later)]} | {
                        'test': int(active[n:].sum())}
        return dict(all=section(np.ones(len(ids), bool)), uncovered=section(residual))

    prices, price_probability = test_prices(frame, ids, y, parent, known, later, group, reserved)
    report = dict(reference=59199611, projection_replay=replay, isolated_pair_counts=pairs, matched_controls=controls,
                  repeated_actions={name: count(value) for name, value in actions.items()},
                  any_new=count(votes >= 1), multiple_new=count(votes >= 2), local_price_probe=prices,
                  counts='Pairs are [fixed, harmed]. Test counts are action counts without labels.',
                  price_design='The fixed probe is for previously untouched F-deck mixed-paying passengers with a '
                  'negative current decision and minimum clean stack agreement of .75. For each positive service, '
                  'contrast exact amount reuse within ±650 booking numbers and farther away, conditional on a '
                  '±25-unit amount neighborhood. Prior work tested whole-sample price recurrence and digit residues. '
                  'Here the new information is the local–remote recurrence difference on the same service. Each '
                  'outer early fold excludes its entire bookings from price donor and outcome training. Later and '
                  'test features use early-only donors. The retrospective cohort and clean scores are frozen.')
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'aligned.npz', ids=ids, y=y, parent=parent, known=known, later=later, residual=residual,
                        votes=votes, price_probability=price_probability, **actions, **crossings)
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    print(report['any_new'], report['multiple_new'])
    print(report['local_price_probe']['later'])


if __name__ == '__main__':
    run()
