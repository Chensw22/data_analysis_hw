"""Rebuild cross-fitted forecasts and test joint order and berth effects on isolated bookings."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from experiment import features as row_features
from paired_view_interactions_n28 import matrices
from route_archived_corrections_on_later_bookings_d02 import OUT as HISTORY
from scored_missing_receipts_d01 import load

OUT = ART / 'dec02_rebuild_reserved_order_models'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/rebuild_reserved_order_models_d02.json'
TAGS = ('reserved-raw-80971', 'booking_contiguous', 'berth_contiguous')
SOURCES = ('categorical_tree', 'histogram_tree', 'regularized_logistic')
ARMS = ('mean', 'stacked', 'separate', 'shuffled_joint', 'actual_joint')


def source_fields(frame):
    cat, categories = row_features(frame, 'engineered_no_ids')
    numeric = np.column_stack(matrices(frame))
    cabin = frame.Cabin.str.split('/', expand=True)
    group = frame.PassengerId.str[:4]
    observed = frame[FEES].gt(0).to_numpy()
    log_charges = np.log1p(frame[FEES].fillna(0).to_numpy())
    other = np.column_stack((frame.Age.fillna(28), frame.CryoSleep.eq(True), frame.Age.lt(13), observed, log_charges))
    booking_size = group.map(group.value_counts()).to_numpy()
    group_values = pd.DataFrame(other).groupby(group).transform('sum').to_numpy() - other
    others = group_values / np.maximum(1, booking_size - 1)[:, None]
    lane = (cabin[0] + cabin[2]).fillna('?')
    berth = pd.to_numeric(cabin[1])
    phase = berth.groupby(lane).rank(method='dense')
    phase = ((phase - .5) / phase.groupby(lane).transform('max')).to_numpy()
    more = np.column_stack((others, booking_size, phase))
    cat = pd.concat((cat, pd.DataFrame(more, index=cat.index).add_prefix('manifest_peer_')), axis=1)
    return cat, categories, np.column_stack((numeric, more)), phase, lane.to_numpy(str)


def fit_sources(design, target, group, train, query, seed):
    cat, categories, numeric = design
    assert not np.isin(group[train], group[query]).any()
    categorical = CatBoostClassifier(iterations=600, depth=6, learning_rate=.048, l2_leaf_reg=7,
                                     cat_features=categories, verbose=False, allow_writing_files=False,
                                     thread_count=2, random_seed=seed)
    histogram = lgb.LGBMClassifier(n_estimators=240, num_leaves=15, learning_rate=.038, min_child_samples=45,
                                   reg_lambda=5, n_jobs=1, verbosity=-1, deterministic=True, force_col_wise=True)
    p_cat = categorical.fit(cat.iloc[train], target[train]).predict_proba(cat.iloc[query], thread_count=2)[:, 1]
    p_hist = histogram.fit(numeric[train], target[train]).predict_proba(numeric[query])[:, 1]
    continuous = np.column_stack((np.nan_to_num(numeric, nan=-1.), np.isnan(numeric).any(1)))
    center, scale = continuous[train].mean(0), continuous[train].std(0).clip(.15)
    raw = ((continuous - center) / scale).clip(-6., 6.)
    p_linear = LogisticRegression(C=.08, max_iter=300).fit(raw[train], target[train]).predict_proba(raw[query])[:, 1]
    return np.column_stack((p_cat, p_hist, p_linear)).clip(.001, .999)


def basis(position):
    knots = np.r_[[0.] * 4, [.25, .50, .75], [1.] * 4]
    values = BSpline.design_matrix(np.nan_to_num(position, nan=0.), knots, 3).toarray()
    return values * np.isfinite(position)[:, None]


def interaction_design(values, category):
    width = values.shape[1]
    index = category[:, None] * width + np.arange(width)
    row, column = np.nonzero(values)
    return csr_matrix((values[row, column], (row, index[row, column])),
                      shape=(len(values), width * (int(category.max()) + 1)))


def readout(retained, y, train, query, penalty):
    x = retained[train]

    def objective(w):
        s = x @ w
        loss = np.logaddexp(0, s) - y[train] * s
        ridge = penalty * w
        return loss.sum() + .5 * np.dot(ridge, w), x.T @ (expit(s) - y[train]) + ridge

    fit = minimize(objective, np.zeros(x.shape[1]), method='L-BFGS-B', jac=True,
                   options=dict(maxiter=350, ftol=1.e-10, gtol=1.e-6))
    if not fit.success:
        raise RuntimeError(fit.message)
    return expit(retained[query] @ fit.x)


def geometry(frame, group, phase, lane):
    marks = frame[FEES].gt(0).to_numpy()
    retail = marks[:, [1, 2]].any(1)
    personal = marks[:, [0, 3, 4]].any(1)
    sleep = frame.CryoSleep.eq(True).to_numpy()
    regime = np.where(sleep & ~retail & ~personal, 0, 1 + retail.astype(int) + 2 * personal)
    booking = (group - group.min()) / (group.max() - group.min())
    lane_code = pd.factorize(lane)[0]
    region = pd.factorize(lane_code * 5 + regime)[0]
    order, berth = basis(booking), basis(phase)
    separate = hstack((interaction_design(order, region), interaction_design(berth, region)), format='csr')

    swapped = phase.copy()
    # Keep the observed berth distribution within the same lane, spending/sleep and coarse booking era.
    matching = region * 4 + np.minimum(3, np.floor(booking * 4)).astype(int)
    rng = np.random.default_rng(31751)
    for cell in np.unique(matching):
        rows = rng.permutation(np.flatnonzero((matching == cell) & np.isfinite(phase)))
        if not len(rows):
            continue
        rows = rows[np.argsort(group[rows], kind='stable')]
        most = int(np.unique(group[rows], return_counts=True)[1].max())
        if len(rows) >= 2 * most:
            donors = np.roll(rows, most)
            assert (group[donors] != group[rows]).all()
            swapped[rows] = phase[donors]
    np.testing.assert_array_equal(np.isfinite(phase), np.isfinite(swapped))
    joint = []
    for positions in (basis(swapped), berth):
        product = (order[:, :, None] * positions[:, None, :]).reshape(len(phase), -1)
        joint.append(hstack((csr_matrix(product), interaction_design(product, region)), format='csr'))
    return separate, joint, int(np.count_nonzero(np.isfinite(phase) & (phase != swapped)))


def fitting_plan(group, phase, reserved):
    physical = pd.Series(phase).groupby(group).transform('median').fillna(-1).to_numpy()
    fallback = allocation(group, 'unknown-berth-36994', 4)
    berth = np.where(physical >= 0, np.minimum(3, (physical * 4).astype(int)), fallback)
    order = group * 4 // (group.max() + 1)
    random = allocation(group, TAGS[0], 4)
    return [np.where(reserved, 4, x) for x in (random, order, berth)]


def fit_stack(y, group, reserved, base_fields, geo, folds):
    separate, products, _ = geo
    history = []
    n = len(y)
    for index, (tag, fold) in enumerate(zip(TAGS, folds, strict=True)):
        scores = np.full((len(group), len(ARMS)), np.nan)
        raw = np.full((len(group), len(SOURCES)), np.nan)
        banks = allocation(group, tag + '-independent-meta-18209', 3)
        for k in range(5):
            train = np.flatnonzero(~reserved[:n] & (fold[:n] != k))
            query = np.flatnonzero(fold == k)
            assert not np.isin(group[train], group[query]).any()
            upstream = np.full((len(group), len(SOURCES)), np.nan)
            queried = []
            for bank in range(3):
                inner_train = train[banks[train] != bank]
                inner_query = train[banks[train] == bank]
                assert not reserved[inner_train].any()
                predictions = fit_sources(base_fields, y, group, inner_train, np.r_[inner_query, query],
                                          17545 + 31 * index + 3 * k + bank)
                upstream[inner_query] = predictions[:len(inner_query)]
                queried.append(predictions[len(inner_query):])
                history.append(dict(protocol=tag, outer=k, inner=bank, training=len(inner_train),
                                    held_meta_training=len(inner_query), held_evaluation=len(query)))
            upstream[query] = np.mean(queried, axis=0)
            raw[query] = upstream[query]
            active = np.r_[train, query]
            assert np.isfinite(upstream[active]).all()
            dense = csr_matrix(np.c_[np.ones(len(active)), logit(upstream[active])])
            additive = hstack((dense, separate[active]), format='csr')
            designs = (dense, additive, *(hstack((additive, part[active]), format='csr') for part in products))
            penalties = np.r_[1., np.full(len(SOURCES), 18.)]
            estimates = [upstream[query].mean(1)]
            for design in designs:
                width = design.shape[1]
                base_width = len(penalties)
                separate_width = min(width, additive.shape[1])
                ridge = np.r_[penalties, np.full(separate_width - base_width, 16.),
                              np.full(width - separate_width, 24.)]
                estimates.append(readout(design, y[train], np.arange(len(train)), np.arange(len(train), len(active)), ridge))
            scores[query] = np.column_stack(estimates)
        assert np.isfinite(scores).all() and np.isfinite(raw).all()
        np.savez_compressed(OUT / f'{tag}.npz', probability=scores, sources=raw, fold=fold, inner=banks)
        print('fitted', tag, flush=True)
    return history


def run():
    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{part}.csv', usecols=lambda field: field != 'Name')
                       for part in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(y, frame.Transported.iloc[:n])
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    reserved = np.isin(group, group[:n][later]) | (np.arange(len(ids)) >= n)
    feature_frame = frame.drop(columns='Transported')
    cat, categories, numeric, phase, lane = source_fields(feature_frame)
    geo = geometry(feature_frame, group, phase, lane)
    folds = fitting_plan(group, phase, reserved)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'design.npz', ids=ids, y=y, group=group, reserved=reserved, folds=np.stack(folds))
    history = fit_stack(y, group, reserved, (cat, categories, numeric), geo, folds)

    with np.load(HISTORY / 'actions.npz') as old:
        for key, value in (('ids', ids), ('y', y), ('parent', parent)):
            np.testing.assert_array_equal(old[key], value)
        uncovered = ~old['full'].any(1)
    marks = frame[FEES].gt(0).to_numpy()
    mixed = marks[:, [1, 2]].any(1) & marks[:, [0, 3, 4]].any(1)
    g_sleep = np.char.startswith(lane, 'G') & frame.CryoSleep.eq(True).to_numpy() & ~marks.any(1)
    f_mixed = np.char.startswith(lane, 'F') & mixed
    scopes = dict(known=known, early=known & ~reserved[:n], later=later, common=known & common[:n],
                  persistent=known & persistent[:n], uncovered_persistent=known & persistent[:n] & uncovered[:n],
                  g_sleep=known & g_sleep[:n], later_g_sleep=later & g_sleep[:n],
                  f_mixed=known & f_mixed[:n], later_f_mixed=later & f_mixed[:n])
    wrong = parent[:n] != y
    assert (wrong & scopes['uncovered_persistent']).sum() == 482

    def assess(actions):
        return {name: count(actions[:n], scope, wrong) for name, scope in scopes.items()} | {'test': int(actions[n:].sum())}

    results, rules = {}, []
    for tag in TAGS:
        with np.load(OUT / f'{tag}.npz') as packet:
            all_scores = np.column_stack((packet['sources'], packet['probability']))
        call = all_scores >= .5
        eps = all_scores[:n].clip(.00001, .99999)
        losses = -np.where(y[:, None], np.log(eps), np.log1p(-eps))
        decisions = dict(zip(SOURCES + ARMS, (call != parent[:, None]).T, strict=True))
        real = decisions['actual_joint']
        decisions['joint_only'] = real & ~decisions['separate'] & ~decisions['shuffled_joint'] & ~decisions['stacked']
        rules.append(decisions)
        comparable = ((call[:n] == y[:, None]) & known[:, None]).sum(0).tolist()
        results[tag] = dict(correct=dict(zip(SOURCES + ARMS, comparable, strict=True)),
                            later_log_loss=dict(zip(SOURCES + ARMS, losses[later].mean(0).tolist(), strict=True)),
                            actions={name: assess(flag) for name, flag in decisions.items()})
        print(tag, results[tag]['correct'], 'joint only', results[tag]['actions']['joint_only']['later'], flush=True)
    repeated = {name: np.count_nonzero([v[name] for v in rules], axis=0) >= 2 for name in rules[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, parent=parent, y=y, **repeated)
    scores = {key: assess(flag) for key, flag in repeated.items()}
    REPORT.write_text(json.dumps(dict(reference=59199611, reserved_labels=int(later.sum()),
        parent_correct=int((known & ~wrong).sum()), compared=int(known.sum()), changed_sham_berths=geo[2],
        fitting=history, splits=results, repeated=scores,
        method='Train categorical boosting, numerical boosting and regularized logistic models from raw outcome-free fields. '
               'Train each meta model on three-way whole-booking cross-fits made entirely inside its outer training data. '
               'Reserve all later bookings and all evaluation bookings for every fit. Split remaining booking groups by hash, '
               'contiguous booking sequence or contiguous median relative berth. Fit spline marginals of booking sequence '
               'and occupied berth rank, then compare real and matched shuffled spline products. Raw prediction features '
               'retain true physical berth. Products are also tested among common and previously uncorrected mistakes. '
               'The historic parent and correction bank are used only after prediction for measurement. Prior exploration '
               'has observed aggregate results on these later labels.'), indent=2) + '\n')
    print('repeated', {key: (val['known'], val['later'], val['uncovered_persistent'], val['test']) for key, val in scores.items()},
          flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
