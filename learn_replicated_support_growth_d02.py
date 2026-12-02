"""Measure whether outcome changes repeat when separate booking panels grow."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from rebuild_reserved_order_models_d02 import OUT as CLEAN, TAGS, source_fields
from route_archived_corrections_on_later_bookings_d02 import OUT as HISTORY
from scored_missing_receipts_d01 import load

OUT = ART / 'dec02_replicated_support_growth'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/learn_replicated_support_growth_d02.json'
SUBSETS = ((0,), (1,), (2,), (3,), (0, 1), (2, 3), (0, 1, 2, 3))
ARMS = ('full_sources', 'same_size_dispersion', 'mean_growth', 'shuffled_growth', 'replicated_growth')


def grow(fields, labels, group, train, requested, panel, seed):
    categorical, cat_columns, numeric = fields
    assert not np.isin(group[train], group[requested]).any()
    bank = np.empty((len(requested), len(SUBSETS), 2))
    for i, keep in enumerate(SUBSETS):
        chosen = train[np.isin(panel[train], keep)]
        assert (len(chosen) > 1) and np.unique(labels[chosen]).size == 2
        ordered = CatBoostClassifier(iterations=225, depth=5, learning_rate=.068, l2_leaf_reg=7,
                                     cat_features=cat_columns, thread_count=2, random_seed=seed,
                                     verbose=False, allow_writing_files=False)
        hist = lgb.LGBMClassifier(n_estimators=130, num_leaves=13, learning_rate=.061, min_child_samples=32,
                                   reg_lambda=5, verbosity=-1, n_jobs=1, deterministic=True, force_col_wise=True)
        fit_ordered = ordered.fit(categorical.iloc[chosen], labels[chosen])
        fit_hist = hist.fit(numeric[chosen], labels[chosen])
        bank[:, i, 0] = fit_ordered.predict_proba(categorical.iloc[requested])[:, 1]
        bank[:, i, 1] = fit_hist.predict_proba(numeric[requested])[:, 1]
    return logit(bank.clip(.001, .999)), np.bincount(panel[train], minlength=4).tolist()


def evidence(bank):
    pooled = bank[:, -1]
    first = bank[:, 4] - bank[:, [0, 1]].mean(1)
    second = bank[:, 5] - bank[:, [2, 3]].mean(1)
    same_sign = np.sign(first) == np.sign(second)
    concordant = np.where(same_sign, np.sign(first) * np.minimum(abs(first), abs(second)), 0.)
    fluctuation = np.mean(abs(bank[:, [0, 2]] - bank[:, [1, 3]]), axis=1)
    simple = (first + second) / 2
    agree = np.sign(concordant[:, 0]) == np.sign(concordant[:, 1])
    cross_family = np.where(agree, np.sign(concordant[:, 0]) * np.min(abs(concordant), axis=1), 0.)
    return pooled, fluctuation, simple, np.column_stack((concordant, cross_family))


def swap_evidence(fields, reference, group, profile, seed):
    rng = np.random.default_rng(seed)
    cut = np.digitize(reference.mean(1), [-2., -.8, 0., .8, 2.])
    strata = 6 * profile + cut
    permuted = np.arange(len(fields))
    for state in np.unique(strata):
        rows = rng.permutation(np.flatnonzero(strata == state))
        rows = rows[np.argsort(group[rows], kind='stable')]
        skip = int(np.unique(group[rows], return_counts=True)[1].max())
        if 2 * skip <= len(rows):
            permuted[rows] = np.roll(rows, skip)
    np.testing.assert_array_equal(np.sort(permuted), np.arange(len(fields)))
    swapped = permuted != np.arange(len(fields))
    assert (group[permuted[swapped]] != group[swapped]).all() and (strata[permuted] == strata).all()
    return fields[permuted], int(swapped.sum())


def support_curves(fields, y, group, reserved, folds, ids):
    n = len(y)
    for a, (tag, fold) in enumerate(zip(TAGS, folds, strict=True)):
        banks = allocation(group, tag + '-curve-reader-47551', 3)
        for k in (4, 0, 1, 2, 3):
            t = np.flatnonzero(~reserved[:n] & (fold[:n] != k))
            q = np.flatnonzero(fold == k)
            assert not np.isin(group[t], group[q]).any()
            path = OUT / f'{tag}_{k}.npz'
            if path.exists():
                with np.load(path) as z:
                    for key, array in [('ids', ids), ('labels', y[t]), ('t', t), ('q', q), ('bank', banks)]:
                        np.testing.assert_array_equal(z[key], array)
                    assert np.isfinite(z['oof']).all() and np.isfinite(z['held']).all()
                continue
            training = np.full((len(t), len(SUBSETS), 2), np.nan)
            future, sizes, plan = [], [], []
            for j in range(3):
                inbound = banks[t] == j
                use, held = t[~inbound], t[inbound]
                panel = allocation(group, f'{tag}-support-{k}-{j}-29333', 4)
                assert not reserved[use].any()
                result, support_sizes = grow(fields, y, group, use, np.r_[held, q], panel, 12841 + 41*a + 3*k + j)
                training[inbound] = result[:len(held)]
                future.append(result[len(held):])
                sizes.append(support_sizes)
                plan.append(panel)
            assert np.isfinite(training).all() and np.isfinite(future).all()
            np.savez_compressed(path, ids=ids, t=t, q=q, labels=y[t], bank=banks, panel=np.stack(plan),
                                oof=training, held=np.stack(future), support=sizes)
            print('curves', tag, k, len(t), len(q), flush=True)


def calibrate(t, q, prob, predicted, y, group, profile, seed):
    base, var, mean, batch = evidence(prob)
    target = tuple(np.mean(parts, axis=0) for parts in zip(*(evidence(p) for p in predicted), strict=True))
    b, v, m, pair = target
    other, train_shuffled = swap_evidence(batch, base, group[t], profile[t], seed)
    fake, test_shuffled = swap_evidence(pair, b, group[q], profile[q], seed + 99)
    x = np.column_stack((base, var))
    z = np.column_stack((b, v))
    common = np.column_stack((x, mean))
    held = np.column_stack((z, m))
    shapes = (base, x, common, np.column_stack((common, other)), np.column_stack((common, batch)))
    requests = (b, z, held, np.column_stack((held, fake)), np.column_stack((held, pair)))
    answers = []
    coefs = []
    for fit, query in zip(shapes, requests, strict=True):
        center, scale = fit.mean(0), fit.std(0).clip(.15)
        model = LogisticRegression(C=.11, max_iter=350).fit((fit-center)/scale, y[t])
        answers.append(model.predict_proba((query-center)/scale)[:, 1])
        coefs.append(model.coef_[0].tolist())
    return np.column_stack(answers), dict(train_permuted=train_shuffled, query_permuted=test_shuffled,
                                          coefficients=coefs)


def run():
    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/f'{part}.csv', usecols=lambda c: c != 'Name')
                       for part in ('train','test')], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    np.testing.assert_array_equal(frame.Transported.iloc[:n], y)
    with np.load(CLEAN/'design.npz') as z:
        np.testing.assert_array_equal(z['ids'], ids)
        np.testing.assert_array_equal(z['y'], y)
        group, reserved, folds = [z[k] for k in ('group','reserved','folds')]
    assert reserved[n:].all() and reserved[np.flatnonzero(later)].all()
    cat, categorical, numeric, _, _ = source_fields(frame.drop(columns='Transported'))
    OUT.mkdir(exist_ok=True)
    support_curves((cat, categorical, numeric), y, group, reserved, folds, ids)

    with np.load(HISTORY/'actions.npz') as z:
        for key, array in [('ids', ids), ('y', y), ('parent', parent)]:
            np.testing.assert_array_equal(z[key], array)
        uncovered = ~z['full'].any(1)
    observed = frame[FEES].gt(0).to_numpy()
    asleep = frame.CryoSleep.eq(True).to_numpy() & ~observed.any(1)
    mixed = observed[:, [1, 2]].any(1) & observed[:, [0, 3, 4]].any(1)
    profile = np.select((asleep, mixed, ~observed.any(1)), (0, 1, 2), 3)
    wrong = y != parent[:n]
    scopes = dict(all=known, later=later, common=known & common[:n], persistent=known & persistent[:n],
                  uncovered=known & persistent[:n] & uncovered[:n])
    for index, name in ((0, 'uncovered_sleep'), (1, 'uncovered_mixed')):
        scopes[name] = scopes['uncovered'] & (profile[:n] == index)
    assert (scopes['uncovered'] & wrong).sum() == 482

    def assess(flags):
        return {name: count(flags[:n], mask, wrong) for name, mask in scopes.items()} | {'test': int(flags[n:].sum())}

    metrics, all_actions = {}, []
    for j, (tag, fold) in enumerate(zip(TAGS, folds, strict=True)):
        score = np.full((len(ids), len(ARMS)), np.nan)
        meta = []
        for k in range(5):
            with np.load(OUT/f'{tag}_{k}.npz') as z:
                t, q, oof, held, sizes = [z[key] for key in ('t', 'q', 'oof', 'held', 'support')]
                np.testing.assert_array_equal(z['labels'], y[t])
                np.testing.assert_array_equal(q, np.flatnonzero(fold == k))
            score[q], detail = calibrate(t, q, oof, held, y, group, profile, 42263 + 41*j + k)
            meta.append(dict(fold=k, sizes=sizes.tolist(), **detail))
        assert np.isfinite(score).all()
        vote = (score >= .5) != parent[:, None]
        action = dict(zip(ARMS, vote.T, strict=True))
        action['replicated_only'] = vote[:, -1] & ~vote[:, :-1].any(1)
        all_actions.append(action)
        hit = (score[:n] >= .5) == y[:, None]
        loss = -np.where(y[:, None], np.log(score[:n].clip(.00001, .99999)), np.log1p(-score[:n].clip(.00001, .99999)))
        metrics[tag] = dict(correct={name: dict(zip(ARMS, hit[mask].sum(0).tolist(), strict=True)) for name, mask in scopes.items()},
                            later_log_loss=dict(zip(ARMS, loss[later].mean(0).tolist(), strict=True)),
                            actions={name: assess(mask) for name, mask in action.items()}, fits=meta)
        np.savez_compressed(OUT/f'{tag}_aligned.npz', ids=ids, y=y, parent=parent, scores=score, **action)
        print(tag, metrics[tag]['correct']['all'], metrics[tag]['actions']['replicated_only']['later'], flush=True)
    repeated = {name: np.count_nonzero([b[name] for b in all_actions], axis=0) >= 2 for name in all_actions[0]}
    decisions = {name: assess(mask) for name, mask in repeated.items()}
    np.savez_compressed(OUT/'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611, errors={name: int((mask & wrong).sum()) for name, mask in scopes.items()},
        splits=metrics, repeated=decisions, method='Train two tree architectures on four disjoint panels within each '
        'calibration fold. Refit to two disjoint pairwise unions and the full context. The change due to pooling is '
        'each refit logit minus the mean logit from the same two component panels. Test whether the two changes '
        'agree in direction and whether that agreement crosses architectures. Compare against full-context scores, '
        'same-size dispersion, mean change, and a same-profile and baseline-score matched shuffle of the agreement '
        'features. The downstream models are refit only on cross-fitted early orders and use no archived probabilities. '
        'No reserved or queried outcome enters source or fusion training. Historical release and error cohort are '
        'used only for retrospective measurement.'), indent=2) + '\n')
    print('repeated', {k: (v['all'],v['later'],v['uncovered'],v['test']) for k,v in decisions.items()}, flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
