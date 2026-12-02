"""Audit frozen exact-profile votes from independent early booking donors."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit

from age_hazard_evidence_n29 import ART, FEES, ROOT
from blind_neural_kernel_benchmark_d01 import allocation
from route_archived_corrections_on_later_bookings_d02 import SOURCES
from scored_missing_receipts_d01 import load

OUT = ART / 'dec02_audit_exact_profile_donors'
BANK = ART / 'dec02_route_archived_corrections' / 'actions.npz'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/audit_exact_profile_donors_d02.json'
REGISTRATION = ('HomePlanet', 'CryoSleep', 'Destination', 'Age', 'VIP')
EXACT = (*REGISTRATION, *FEES, 'deck', 'side')
PARTY = (*EXACT, 'party', 'slot')
HASHES = ('archived-correction-held-fit-57331', 'peer-covariance-64489')
OUTER_HASH = 'cross-view-graph-16447'


def profile_vote(frame, fields, group, y, donors):
    profile = frame.groupby(list(fields), dropna=False, sort=False).ngroup().to_numpy()
    labels = pd.DataFrame({'profile': profile[donors], 'group': group[donors], 'label': y[donors]})
    bookings = labels.groupby(['profile', 'group']).label.agg(['min', 'max'])
    pair = pd.MultiIndex.from_arrays([profile, group], names=bookings.index.names)
    out = []
    for category, table in (
        ('negative', bookings.loc[~bookings['max']]),
        ('positive', bookings.loc[bookings['min']]),
        ('mixed', bookings.loc[bookings['min'] != bookings['max']]),
    ):
        total = table.groupby(level='profile').size()
        matching_orders = total.reindex(profile, fill_value=0).to_numpy()
        own = pair.isin(table.index)
        out.append((matching_orders - own).astype(np.int16))
    return np.stack(out, axis=1)


def votes(support, parent, minimum=1):
    opposed = np.where(parent, support[:, 0], support[:, 1])
    aligned = np.where(parent, support[:, 1], support[:, 0])
    return (opposed >= minimum) & (aligned == 0) & (support[:, 2] == 0)


def reference_overlap(ids, y, group, later, reserved):
    historical = ART / 'nov26_latent_passenger_difficulty' / 'panel.npz'
    archive = ART / 'nov30_tabicl_pair_evidence' / 'reference.npz'
    with np.load(historical) as panel, np.load(archive) as reference:
        np.testing.assert_array_equal(panel['passenger'], ids)
        np.testing.assert_array_equal(reference['ids'], ids)
        np.testing.assert_array_equal(reference['later'], later)
        components = panel['names'][-3:].tolist()
        confidence = abs(logit(np.median(panel['scores'][:, -3:], axis=1).clip(.003, .997)))
        np.testing.assert_array_equal(confidence, reference['conf'])

    overlaps = {}
    for name, folder, filename, columns in (
        ('Mitra', 'nov23_full_roster_booking_validation', 'mitra96_fold_{fold}.npz',
         ('train', 'query', 'training_labels')),
        ('Nori fare', 'nov26_nori_fare_party', 'own{fold}.npz', ('t', 'q', 'labels')),
    ):
        results = []
        for fold in range(8):
            with np.load(ART / folder / filename.format(fold=fold)) as saved:
                train, query, labels = (saved[column] for column in columns)
            np.testing.assert_array_equal(labels, y[train])
            assert not np.isin(group[train], group[query]).any()
            results.append(dict(retained_order_training_rows=int(reserved[train].sum()),
                                later_query_rows=int(later[query].sum())))
        overlaps[name] = results
    return dict(candidate_source_count=len(SOURCES), confidence_components=components, historical_folds=overlaps,
                direct_fit_audit='New supervised fitting in the 28 archived sources and the routing heads '
                'explicitly excludes whole reserved bookings in the reviewed source. The peer covariance '
                'source uses learning, the sparse kernels use trainable, the bootstrapped accuracy model '
                'uses the earlier constraint fit, and aligned booking gradients inherit the transfer split.',
                inherited_exposure='The three-model reference confidence matches all archived values exactly. '
                'At least two underlying historical cross-fits included outcomes of other reserved bookings. '
                'The shared reference decisions and residual cohort also have prior development history. '
                'This is held-out evaluation for the new fits and donor lookups, not an end-to-end untouched block.')


def mechanisms(frame, early, known, later, residual, wrong, parent, y, group, early_rows, exact, party):
    n = len(y)
    observed = frame[FEES].gt(0).to_numpy()
    personal = observed[:, [0, 3, 4]].any(1)
    retail = observed[:, [1, 2]].any(1)
    zero = ~(personal | retail)
    asleep, awake = frame.CryoSleep.eq(True), frame.CryoSleep.eq(False)
    paid_regimes = dict(both=personal & retail, personal_only=personal & ~retail, retail_only=retail & ~personal,
                        asleep_no_positive=asleep & zero, awake_no_positive=awake & zero,
                        unknown_sleep_no_positive=~(asleep | awake) & zero)
    assert np.column_stack(list(paid_regimes.values())).sum(1).min() == 1
    assert np.column_stack(list(paid_regimes.values())).sum(1).max() == 1
    masks = dict(**paid_regimes, party=frame.party.gt(1), solo=frame.party.eq(1),
                 missing_registration=frame[list(REGISTRATION)].isna().any(axis=1),
                 missing_receipt=frame[FEES].isna().any(axis=1), missing_cabin=frame.Cabin.isna(),
                 complete=frame[[*REGISTRATION, *FEES, 'Cabin']].notna().all(axis=1),
                 g_asleep_parent_true=frame.deck.eq('G') & asleep & parent,
                 f_mixed_parent_false=frame.deck.eq('F') & personal & retail & ~parent)
    masks.update({f'deck_{deck}': frame.deck.eq(deck) for deck in sorted(frame.deck.dropna().unique())})

    def population(mask):
        mask = np.asarray(mask) & residual
        return {key: [int((mask[:n] & scope & wrong).sum()), int((mask[:n] & scope & ~wrong).sum())]
                for key, scope in [('known', known), ('early', early), ('later', later)]} | {
                    'test': int(mask[n:].sum())}

    out = {key: population(mask) for key, mask in masks.items()}
    exact_fields = (
        ('registration_receipt', profile_vote(frame, (*REGISTRATION, *FEES), group, y, early_rows)),
        ('deck_side', exact), ('deck_side_party', party),
        ('full_cabin', profile_vote(frame, (*REGISTRATION, *FEES, 'Cabin'), group, y, early_rows)),
    )
    collisions = {}
    for name, support in exact_fields:
        negative = (support[:, 0] > 0) | (support[:, 2] > 0)
        positive = (support[:, 1] > 0) | (support[:, 2] > 0)
        label_opp = np.where(y, negative[:n], positive[:n])
        label_same = np.where(y, positive[:n], negative[:n])
        label_masks = dict(both_donor_outcomes=negative & positive, any_donor=negative | positive,
                           any_donor_opposing_true_label=np.r_[label_opp, np.zeros(len(frame) - n, bool)],
                           all_donors_oppose_true_label=np.r_[label_opp & ~label_same, np.zeros(len(frame) - n, bool)])
        collisions[name] = {key: population(mask) for key, mask in label_masks.items()}
    return dict(count_format='[incumbent wrong, incumbent correct], test = unlabeled row count',
                evidence=out, diagnostic_collisions=collisions,
                interpretation='Outcomes disagree among many records sharing registration, bills and deck/side, '
                'especially when there are no positive charges. Full cabin matches are nearly absent. '
                'These results do not identify label noise. Both G-deck sleepers predicted transported and F-deck '
                'mixed spenders predicted not transported have replicated error exposure and wider test reach. '
                'The first is the higher-risk cohort. A next test would leave out entire contiguous berth blocks '
                'when estimating positive-vote error risk and contrast joint berth/run information against the '
                'same G-deck sleeper cohort without that context. This is a hypothesis about a follow-up signal.')


def run():
    ids, y, parent, known, later, _, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / name, usecols=lambda col: col != 'Name')
                       for name in ('train.csv', 'test.csv')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(y, frame.Transported.iloc[:n])
    group = frame.PassengerId.str[:4].to_numpy()
    frame[['deck', 'berth', 'side']] = frame.Cabin.str.split('/', expand=True)
    frame['party'] = frame.groupby(group).PassengerId.transform('size')
    frame['slot'] = frame.PassengerId.str[5:]
    with np.load(BANK) as archive:
        for key, value in (('ids', ids), ('y', y), ('parent', parent)):
            np.testing.assert_array_equal(archive[key], value)
        uncovered = ~archive['full'].any(1)
    residual = persistent & uncovered
    wrong = y != parent[:n]
    reserved = np.isin(group, group[:n][later])
    early = known & ~reserved[:n]
    early_rows = np.flatnonzero(early)
    assert not np.isin(group[early_rows], group[:n][later]).any()
    assert ((known & residual[:n] & wrong).sum(), (known & residual[:n] & ~wrong).sum()) == (482, 5384)
    nseg = np.minimum(group.astype(int) // 2500, 3)
    ages = frame.copy()
    ages['Age'] = (ages.Age // 5) * 5
    amounts = frame.copy()
    amounts[FEES] = np.ceil(np.log2(1 + amounts[FEES]))
    joint = amounts.copy()
    joint['Age'] = ages.Age
    actions = {}
    fits = {}
    reports = {}

    def score(action, universe):
        action = action & universe
        def rows(scope):
            take = action[:n] & scope
            return [int((take & wrong).sum()), int((take & ~wrong).sum()), len(np.unique(group[:n][take]))]
        def test():
            take = action[n:]
            return [int(take.sum()), len(np.unique(group[n:][take]))]
        stats = {}
        for direction, eligible in [('all', np.ones(len(ids), bool)), ('to_true', ~parent), ('to_false', parent)]:
            action_before = action
            action = action & eligible
            stats[direction] = dict(early=rows(early), later=rows(later), test=test())
            action = action_before
        stats['booking_segments'] = {}
        for index in range(4):
            action_before = action
            action = action & (nseg == index)
            stats['booking_segments'][str(index)] = dict(early=rows(early), later=rows(later), test=test())
            action = action_before
        return stats

    def record(name, support, eligible):
        for minimum in (1, 2):
            label = f'{name}_min{minimum}'
            action = votes(support, parent, minimum) & eligible
            actions[label] = action & residual
            reports[label] = score(action, residual)

    for name, fields, data in (
        ('exact', EXACT, frame), ('party', PARTY, frame),
        ('coarsen_age', EXACT, ages), ('coarsen_amounts', EXACT, amounts),
        ('coarsen_age_and_amounts', EXACT, joint),
        *((f'omit_{field}', tuple(value for value in EXACT if value != field), frame) for field in EXACT),
        ('omit_deck_and_side', tuple(value for value in EXACT if value not in {'deck', 'side'}), frame),
    ):
        support = profile_vote(data, fields, group, y, early_rows)
        fits[name] = support
        record(name, support, np.ones(len(ids), bool))

    outer = allocation(group, OUTER_HASH, 4)
    for index, seed in enumerate(HASHES):
        part = allocation(group, seed, 2)
        for subtype, fields in [('exact', EXACT), ('party', PARTY)]:
            name = f'{subtype}_hash{index + 1}'
            independent = np.zeros((len(ids), 2), bool)
            no_own_split = np.zeros_like(independent)
            for split in (0, 1):
                key = f'{name}_part{split}'
                donors = np.flatnonzero(early & (part[:n] == split))
                eligible = ~np.r_[early & (part[:n] == split), np.zeros(len(ids) - n, bool)]
                assert not np.isin(group[donors], group[np.r_[np.flatnonzero(eligible[:n] & known), np.arange(n, len(ids))]]).any()
                support = profile_vote(frame, fields, group, y, donors)
                fits[key] = support
                no_own_split[:, split] = eligible
                independent[:, split] = votes(support, parent) & eligible
                record(key, support, eligible)
            actions[f'{name}_crossfit'] = independent.any(1) & residual
            reports[f'{name}_crossfit'] = score(independent.any(1), residual)
            actions[f'{name}_both'] = independent.all(1) & residual
            reports[f'{name}_both'] = score(independent.all(1), residual)
            double = independent.all(1)
            for fold in range(4):
                observed = np.flatnonzero(early & (outer[:n] == fold))
                fold_votes = []
                for split in (0, 1):
                    donors = np.flatnonzero(early & (part[:n] == split) & (outer[:n] != fold))
                    assert not np.isin(group[observed], group[donors]).any()
                    support = profile_vote(frame, fields, group, y, donors)
                    fold_votes.append(votes(support, parent)[observed])
                double[observed] = np.logical_and(*fold_votes)
            actions[f'{name}_both_with_early_crossfit'] = double & residual
            reports[f'{name}_both_with_early_crossfit'] = score(double, residual)
            both_held = no_own_split.all(1) & residual
            reports[f'{name}_independent_held_disagreement'] = score(independent.any(1) & ~votes(fits[subtype], parent),
                                                                      both_held)

    report = dict(reference=59199611, exact_fields=EXACT, party_fields=PARTY, early_donor_rows=len(early_rows),
                  early_donor_bookings=len(np.unique(group[early_rows])), hash_seeds=HASHES, early_outer_hash=OUTER_HASH,
                  unresolved_population=mechanisms(frame, early, known, later, residual, wrong, parent, y, group,
                                                   early_rows, fits['exact'], fits['party']),
                  direct_and_inherited_validation=reference_overlap(ids, y, group, later, reserved),
                  action_scores=reports, result_format='early/later [fixed, harmed, changed distinct orders]; '
                  'test [changed passengers, changed distinct orders]',
                  premise='All observed matching labels must oppose the current action. Count each distinct booking '
                  'once, using no matching label from the focal booking. An internally split booking blocks a flip. '
                  'Missing matches missing. Ledger and registration values are used as recorded. Hash split 1 uses '
                  'the previously fixed archive routing salt and split 2 independently uses the prior covariance salt. '
                  'The two halves only both apply to later and unlabeled rows. For a separate early estimate with '
                  'two votes, a fixed third hash excludes the query quarter from both halves. '
                  'Historical correction bank and baseline define the audit cohort. No later labels enter the donor '
                  'tables. The cohort and comparison remain a retrospective analysis. Segments are booking numbers '
                  'below 2500, 2500–4999, 5000–7499 and 7500 onward, because clock/calendar timestamps are absent.',
                  historical_comparison='The closest registration conflict search counts mismatched fields including '
                  'berth number and uses nearest matches on its own partitions. The exact-profile location rank '
                  'learns a within-profile ranking and shrunk cell odds. Earth-traveller twin ranking uses shrinkage '
                  'and context. The frozen donor rule uses identical raw registration, ledger, deck and side with '
                  'an all-matching-bookings agreement gate and no outcome-fitted location score.')
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'aligned.npz', ids=ids, y=y, parent=parent, known=known, early=early, later=later,
                        residual=residual, **actions, **{f'support_{key}': value for key, value in fits.items()})
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    for key, item in reports.items():
        print(key, item['all'])


if __name__ == '__main__':
    run()
