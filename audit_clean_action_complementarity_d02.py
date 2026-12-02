"""Replay clean model action banks and check their overlap against the scored release."""
from itertools import combinations
import json

import numpy as np
import pandas as pd

import learn_discrete_receipt_likelihood_d02 as ledger
import learn_three_action_repair_policy_d02 as policy
import match_foundation_context_to_held_manifest_d02 as foundation
import rebuild_reserved_order_models_d02 as baseline
from age_hazard_evidence_n29 import ART, FEES, ROOT
from route_archived_corrections_on_later_bookings_d02 import OUT as HISTORY
from scored_missing_receipts_d01 import load

OUT = ART / 'dec02_audit_clean_action_complementarity'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/audit_clean_action_complementarity_d02.json'
FAMILIES = dict(baseline=baseline.OUT, foundation=foundation.OUT, policy=policy.OUT, ledger=ledger.OUT)
PRIMARY = dict(baseline='stacked', foundation='trees_matched', policy='cohort_robust_gain', ledger='full_prefix')
DISTINCT = dict(baseline='joint_only', foundation='added_by_matching', policy='actual_only', ledger='amount_prefix_only')


def verify(packet, **expected):
    for key, vector in expected.items():
        np.testing.assert_array_equal(packet[key], vector, err_msg=key)


def replay_scores(tag, ids, y, parent):
    result = {}
    with np.load(baseline.OUT / f'{tag}.npz') as z:
        decisions = ((np.column_stack([z['sources'], z['probability']]) >= .5) != parent[:, None]).T
        raw = dict(zip(baseline.SOURCES + baseline.ARMS, decisions, strict=True))
    raw['joint_only'] = raw['actual_joint'] & ~raw['separate'] & ~raw['shuffled_joint'] & ~raw['stacked']
    result['baseline'] = raw
    with np.load(foundation.OUT / f'{tag}.npz') as z:
        verify(z, ids=ids, y=y, parent=parent)
        decisions = ((z['probabilities'] >= .5) != parent[:, None]).T
        full, random, matched, plain, blend_full, blend_random, blend_match = decisions
        result['foundation'] = dict(zip(foundation.MODES + ('trees', 'trees_complete', 'trees_random', 'trees_matched'),
                                        decisions, strict=True),
                                    matched_only=matched & ~full & ~random,
                                    added_by_matching=blend_match & ~plain & ~blend_full & ~blend_random,
                                    added_by_foundation=blend_full & ~plain & full)
        verify(z, **result['foundation'])
    with np.load(policy.OUT / f'{tag}.npz') as z:
        verify(z, ids=ids, y=y)
        actions = z['scores'].argmax(2)
        decisions = (actions != 0) & ((actions == 2) != parent[:, None])
        result['policy'] = dict(zip(policy.MODES, decisions.T, strict=True),
                                actual_only=decisions[:, -1] & ~decisions[:, :-1].any(1))
    with np.load(ledger.OUT / f'{tag}.npz') as z:
        verify(z, ids=ids, y=y, parent=parent)
        decisions = (z['probabilities'] >= .5) != parent[:, None]
        incremental = decisions[:, 3] & ~decisions[:, :3].any(1)
        result['ledger'] = dict(zip(ledger.ARMS, decisions.T, strict=True),
                                 amount_prefix_only=incremental, generative_agreement=incremental & decisions[:, 4])
        verify(z, **result['ledger'])
    return result


def check_isolation(ids, y, group, reserved, folds):
    n = len(y)
    folds_checked = []
    for tag, fold in zip(baseline.TAGS, folds, strict=True):
        with np.load(baseline.OUT / f'{tag}.npz') as z:
            verify(z, fold=fold)
            baseline_inner = z['inner']
        for k in range(5):
            train, query = np.flatnonzero(~reserved[:n] & (fold[:n] != k)), np.flatnonzero(fold == k)
            assert not np.isin(group[train], group[query]).any()
            with np.load(foundation.OUT / f'{tag}_{k}.npz') as z:
                verify(z, ids=ids[query], query=query, complete=train, y_complete=y[train])
                for key in ('random_context', 'context_0', 'context_1', 'context_2', 'context_3'):
                    assert np.isin(z[key], train).all()
            with np.load(policy.OUT / f'{tag}_{k}_references.npz') as z:
                verify(z, ids=ids, train=train, query=query, y_train=y[train])
                inner = z['bank']
            with np.load(ledger.OUT / f'{tag}_{k}_bank.npz') as z:
                verify(z, ids=ids, t=train, q=query, bank=inner)
            with np.load(ledger.OUT / f'{tag}_{k}.npz') as z:
                verify(z, ids=ids, train=train, query=query, labels=y[train])
            for banks in (baseline_inner, inner):
                for h in range(3):
                    fit, hold = train[banks[train] != h], train[banks[train] == h]
                    assert not reserved[fit].any() and not np.isin(group[fit], group[np.r_[hold, query]]).any()
            folds_checked.append(dict(split=tag, outer_fold=k, train=len(train), query=len(query)))
    return folds_checked


def run():
    ids, y, parent, known, later, _, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / file, usecols=lambda col: col != 'Name')
                       for file in ('train.csv', 'test.csv')], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    np.testing.assert_array_equal(frame.Transported.iloc[:n], y)
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    reserved = np.isin(group, group[:n][later]) | (np.arange(len(ids)) >= n)
    with np.load(baseline.OUT / 'design.npz') as z:
        verify(z, ids=ids, y=y, group=group, reserved=reserved)
        folds = z['folds']
    for folder in list(FAMILIES.values())[1:]:
        with np.load(folder / 'design.npz') as z:
            verify(z, ids=ids, y=y, group=group, reserved=reserved, folds=folds)
    isolation = check_isolation(ids, y, group, reserved, folds)
    with np.load(HISTORY / 'actions.npz') as archive:
        verify(archive, ids=ids, y=y, parent=parent)
        uncovered = persistent & ~archive['full'].any(1)

    split = [replay_scores(tag, ids, y, parent) for tag in baseline.TAGS]
    repeated, ever = {}, {}
    for name, folder in FAMILIES.items():
        options = split[0][name]
        votes = {key: np.count_nonzero([s[name][key] for s in split], axis=0) for key in options}
        repeated[name] = {key: count >= 2 for key, count in votes.items()}
        ever[name] = {key: count > 0 for key, count in votes.items()}
        with np.load(folder / 'actions.npz') as z:
            verify(z, ids=ids, y=y, parent=parent, **repeated[name])

    wrong = y != parent[:n]
    early = known & ~reserved[:n]
    paid = frame[FEES].gt(0).to_numpy()
    mix = paid[:, [0, 3, 4]].any(1) & paid[:, [1, 2]].any(1)
    sleep = frame.CryoSleep.eq(True).to_numpy() & ~paid.any(1)
    deck = frame.Cabin.str.split('/', expand=True)[0]
    scopes = dict(all=np.ones(len(ids), bool), uncovered=uncovered, uncovered_mixed=uncovered & mix,
                  uncovered_sleep=uncovered & sleep, uncovered_g_sleep_transport=uncovered & sleep & deck.eq('G') & parent,
                  uncovered_f_mixed_stay=uncovered & mix & deck.eq('F') & ~parent)
    assert (known & wrong & uncovered[:n]).sum() == 482

    def count(flag):
        result = {}
        for key, scope in scopes.items():
            picked = flag & scope
            table = {
                region: [int((picked[:n] & rows & wrong).sum()), int((picked[:n] & rows & ~wrong).sum())]
                for region, rows in [('known', known), ('early', early), ('later', later)]
            }
            table['test'] = int(picked[n:].sum())
            result[key] = table
        return result

    def pack(bank, keys):
        return {name: bank[name][key] for name, key in keys.items()}

    primary, novel = pack(repeated, PRIMARY), pack(repeated, DISTINCT)
    primary_votes = np.column_stack(list(primary.values())).sum(1)
    novel_votes = np.column_stack(list(novel.values())).sum(1)
    any_repeated = {name: np.column_stack(list(masks.values())).any(1) for name, masks in repeated.items()}
    any_single = {name: np.column_stack(list(masks.values())).any(1) for name, masks in ever.items()}
    clean_reference = primary['baseline'] | primary['foundation']
    checks = dict(one_primary=primary_votes >= 1, two_primary=primary_votes >= 2,
                  one_distinct=novel_votes >= 1, two_distinct=novel_votes >= 2,
                  any_repeated=np.column_stack(list(any_repeated.values())).any(1),
                  any_single=np.column_stack(list(any_single.values())).any(1),
                  policy_and_ledger=primary['policy'] & primary['ledger'],
                  policy_only_beyond_reference=primary['policy'] & ~clean_reference & ~primary['ledger'],
                  ledger_only_beyond_reference=primary['ledger'] & ~clean_reference & ~primary['policy'],
                  both_beyond_reference=primary['policy'] & primary['ledger'] & ~clean_reference)
    pairwise = {f'{a}_with_{b}': count(primary[a] & primary[b]) for a, b in combinations(primary, 2)}
    primary_only = {name: count(mask & (primary_votes == 1)) for name, mask in primary.items()}
    stacks = []
    for tag in baseline.TAGS:
        with np.load(baseline.OUT / f'{tag}.npz') as z:
            stacks.append(z['probability'][:, baseline.ARMS.index('stacked')])
    probability = np.column_stack(stacks)
    incumbent_support = np.where(parent[:, None], probability, 1 - probability).min(1)
    common_support = {f'minimum_{minimum}': count(incumbent_support >= minimum) for minimum in (.5, .75, .9)}
    report = dict(reference=59199611, fixed_primary=PRIMARY, controls_excluded=DISTINCT,
                  population=count(np.ones(len(ids), bool)), fitting_packets=isolation,
                  pooled_all_arms=sum(len(bank) for bank in repeated.values()),
                  primary={name: count(mask) for name, mask in primary.items()}, primary_exclusive=primary_only,
                  distinct={name: count(mask) for name, mask in novel.items()}, pairwise_primary=pairwise,
                  every_arm_within_family={name: count(mask) for name, mask in any_repeated.items()},
                  combinations={name: count(mask) for name, mask in checks.items()},
                  aligned_clean_stack_probability_floor=common_support,
                  format='Labeled rows report [number corrected, number newly wrong]; test counts have no labels.',
                  method='Verify actions against stored score packets on each booking partition, then rebuild the '
                  'original at-least-two-of-three rule. The primary variants are the baseline stack, the matching '
                  'blend, the robust cohort objective and the full-prefix ledger model, defined by each '
                  'experiment role without a threshold search. A simple two-primary vote is tested without fit. '
                  'A row counterfactual is credited once even if multiple variants would change it. The coverage '
                  'across all variants is an upper bound within these saved decisions if true labels were known. '
                  'Foundation partly reuses the baseline stack. Policy and ledger share reference inputs. Their '
                  'votes are distinct methods with shared inputs. Earlier values describe held-booking outputs of '
                  'those models on an overlapping development cohort. Later booking labels are excluded from all '
                  'new components. Historically selected reference decisions and cohort membership still limit '
                  'how far to extrapolate this retrospective check.')
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'aligned.npz', ids=ids, y=y, parent=parent, known=known, later=later, early=early,
                        **{f'scope_{name}': mask for name, mask in scopes.items()},
                        **{f'primary_{name}': mask for name, mask in primary.items()},
                        **{f'distinct_{name}': mask for name, mask in novel.items()},
                        incumbent_support=incumbent_support, **checks)
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    for name, result in report['combinations'].items():
        print(name, result['all'], result['uncovered'])


if __name__ == '__main__':
    run()
