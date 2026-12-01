"""Test cohort-protected accuracy training with gradient boosting as a separate learner."""
import json

import lightgbm as lgb
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from scored_missing_receipts_d01 import load
from train_accuracy_with_cohort_constraints_d01 import MODES as NEURAL_MODES, NAMES, OUT as DESIGN, shuffle_groups

OUT = ART / 'dec01_boost_accuracy_with_cohort_constraints'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/boost_accuracy_with_cohort_constraints_d01.json'
TAGS = ('tree-accuracy-cohorts-95467', 'tree-accuracy-cohorts-54829', 'contiguous')
MODES = (*NEURAL_MODES, 'warm_relative_shuffle', 'warm_relative_cohorts')


def changes(z, response, base_smooth):
    direction = 2 * response - 1
    chance = expit(z)
    violated = expit(-direction * z / .4)
    soft_error = violated - base_smooth
    slope = -direction * violated * (1 - violated) / .4
    # A nonnegative curvature approximation for the smooth classification objective.
    curvature = violated * (1 - violated) / (.4**2)
    return chance - response, chance * (1 - chance), soft_error, slope, curvature


def train_fold(x, y, prior, cohort, t, q, seed):
    label, initial = y[t].astype(float), prior[t]
    initial_smooth = expit((1 - 2 * label) * initial / .4)
    right = (initial >= 0) == y[t]
    fake = shuffle_groups(cohort[t], initial, right, seed)
    np.testing.assert_array_equal(np.bincount(cohort[t][right]), np.bincount(fake[right]))
    table = lgb.Dataset(x[t], label=label, init_score=initial, free_raw_data=False)
    options = dict(verbosity=-1, seed=seed, num_threads=1, force_col_wise=True, deterministic=True,
                   learning_rate=.045, num_leaves=12, min_data_in_leaf=45, lambda_l2=5)
    warm = lgb.train(options | {'objective': 'binary'}, table, num_boost_round=32)
    start = initial + warm.predict(x[t], raw_score=True)
    baseline = prior[q] + warm.predict(x[q], raw_score=True)
    scores, active = [], []
    for mode in MODES:
        dual = np.zeros(len(NAMES))
        groups = fake if mode in ('shuffled_constraints', 'warm_relative_shuffle') else cohort[t]
        size = np.bincount(groups[right], minlength=len(NAMES))
        assert (size > 0).all()
        start_harm = changes(start, label, initial_smooth)[2][right].clip(0)
        target = np.bincount(groups[right], weights=start_harm, minlength=len(size)) / size
        limit = (.8 * target).clip(.0001, .015) if mode.startswith('warm_relative_') else .015
        active_peak = 0

        def objective(z, packet):
            nonlocal active_peak
            grad, hess, loss_diff, slope, curvature = changes(z, packet.get_label(), initial_smooth)
            penalty = .035 * (z - initial)
            if mode == 'log_loss':
                return grad + penalty, hess + .035
            weight = np.zeros(len(t))
            if mode not in ('log_loss', 'smooth_accuracy'):
                increase = np.bincount(groups[right], weights=loss_diff[right].clip(0), minlength=len(size)) / size
                dual[:] = (dual + .35 * (increase - limit)).clip(0, 2)
                harmed = right & (loss_diff > 0)
                weight[harmed] = len(t) * dual[groups[harmed]] / size[groups[harmed]]
                active_peak = max(active_peak, int(np.count_nonzero(dual)))
            return (.35 * grad + (.65 + weight) * slope + penalty,
                    .35 * hess + (.65 + weight) * curvature + .035)

        data = lgb.Dataset(x[t], label=label, init_score=start)
        fitted = lgb.train(options | {'objective': objective}, data, num_boost_round=138)
        scores.append(baseline + fitted.predict(x[q], raw_score=True))
        active.append([int(np.count_nonzero(dual)), active_peak])
    return np.column_stack(scores), active


def earlier_routing(ids, y, parent, early, known, later, cohort, tree_votes):
    with np.load(DESIGN / 'actions.npz') as archive:
        for key, expected in (('ids', ids), ('y', y), ('parent', parent)):
            np.testing.assert_array_equal(archive[key], expected)
        neural = archive['constrained']
    n = len(y)
    wrong = y != parent[:n]
    methods = dict(parent=np.zeros(len(ids), bool), neural=neural)
    methods.update({k: tree_votes[k] for k in ('native', 'smooth', 'real', 'warm_relative')})
    gain = np.where(wrong, 1, -1)
    moves = np.zeros(len(ids), bool)
    choices = {}
    upper = 0
    for j, label in enumerate(NAMES):
        cell = cohort == j
        effects = {k: int(gain[early & cell[:n] & a[:n]].sum()) for k, a in methods.items()}
        best = max(effects, key=effects.__getitem__)
        moves[cell] = methods[best][cell]
        oracle = max(int(gain[known & cell[:n] & a[:n]].sum()) for a in methods.values())
        upper += oracle
        choices[label] = dict(early_choice=best, early_net=effects[best], oracle_net=oracle)
    return dict(choices=choices, in_sample_net_ceiling=upper, early=count(moves[:n], early, wrong),
                later=count(moves[:n], later, wrong), test=int(moves[n:].sum()))


def run():
    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    with np.load(DESIGN / 'design.npz') as a:
        np.testing.assert_array_equal(a['ids'], ids)
        np.testing.assert_array_equal(a['y'], y)
        raw, group, early, prior, cohort = (a[k] for k in ('raw', 'group', 'early', 'prior', 'cohort'))
    np.testing.assert_array_equal(prior >= 0, parent)
    assert not np.isin(group[:n][early], group[:n][later]).any()
    wrong = y != parent[:n]
    scopes = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=later,
                  solo_mixed_awake=known & (cohort[:n] // 2 == 0), solo_zero_sleep=known & (cohort[:n] // 2 == 1))

    def measure(v):
        return {k: count(v[:n], m, wrong) for k, m in scopes.items()} | {'test': int(v[n:].sum())}

    results, changes_by_split = {}, []
    OUT.mkdir(exist_ok=True)
    for i, tag in enumerate(TAGS):
        fold = group[:n] * 4 // (group.max() + 1) if tag == 'contiguous' else allocation(group[:n], tag, 4)
        scores = np.full((len(ids), len(MODES)), np.nan)
        dual_counts = []
        for k in range(5):
            t = np.flatnonzero(early & (fold != k))
            q = np.flatnonzero(fold == k) if k < 4 else np.arange(n, len(ids))
            assert not np.isin(group[t], group[q]).any()
            scores[q], active = train_fold(raw, y, prior, cohort, t, q, 9371 + 29 * i + k)
            dual_counts.append(active)
        assert np.isfinite(scores).all()
        native, smooth, sham, real, warmed_sham, warmed = ((scores >= 0) != parent[:, None]).T
        actions = dict(native=native, smooth=smooth, sham=sham, real=real,
                       real_only=real & ~native & ~smooth & ~sham, independent_of_grouping=real & sham & ~native & ~smooth,
                       warm_relative=warmed, warm_relative_only=warmed & ~native & ~smooth & ~real & ~warmed_sham)
        changes_by_split.append(actions)
        results[tag] = dict(correct=dict(zip(MODES, ((scores[:n][known] >= 0) == y[known, None]).sum(0).tolist())),
                            active_end_and_peak_constraints=dual_counts, actions={k: measure(v) for k, v in actions.items()})
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, parent=parent, scores=scores, **actions)
        print(tag, results[tag]['correct'], results[tag]['actions']['real_only'], flush=True)
    repeated = {k: np.count_nonzero([v[k] for v in changes_by_split], axis=0) >= 2 for k in changes_by_split[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    routing = earlier_routing(ids, y, parent, early, known, later, cohort, repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611, splits=results, repeated={k: measure(v) for k, v in repeated.items()}, routing=routing,
        method='Train matched warm-started boosters with offsets from the current release. Compare BCE, '
               'smooth accuracy, and protected accuracy with the same eight cohort definitions and '
               'initially correct passenger loss as the neural comparison. The placebo preserves the '
               'cohort counts within confidence, correctness, and decision direction. Also test a limit '
               'at 80% of the warm start harm in the training orders, capped at the original budget, '
               'so already small tree losses activate the constraints. Later bookings '
               'never train the model, and train and evaluation bookings are disjoint. Test fits use '
               'the same labeled pool; real and shuffled grouping share tree configurations. '
               'As a routing diagnostic, select one repeated prediction per cohort using earlier bookings '
               'and score later held-out bookings. The in-sample ceiling uses true outcomes for all cohorts.'), indent=2) + '\n')
    print({k: measure(v) for k, v in repeated.items()}, flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
