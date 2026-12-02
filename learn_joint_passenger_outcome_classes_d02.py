"""Compare binary and coupled multiclass targets on bookings isolated from training."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from rebuild_reserved_order_models_d02 import OUT as CLEAN, TAGS
from route_archived_corrections_on_later_bookings_d02 import OUT as HISTORY
from scored_missing_receipts_d01 import load


OUT = ART / 'dec02_joint_passenger_outcome_classes'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/learn_joint_passenger_outcome_classes_d02.json'
CLASSES = ('g_sleep', 'other_sleep', 'f_mixed', 'other_mixed', 'other')
ARMS = ('binary', 'shuffled_conditional', 'shuffled_marginal', 'real_conditional', 'real_marginal')
BLEND = ('binary', 'shuffled_conditional', 'real_conditional', 'real_marginal')


def features(frame, group):
    cabin = frame.Cabin.str.split('/', expand=True)
    deck = cabin[0].fillna('?').to_numpy(str)
    berth = pd.to_numeric(cabin[1]).to_numpy()
    fees = frame[FEES].to_numpy(float)
    charges = np.nan_to_num(fees, nan=0.)
    log_charge = np.log1p(charges)
    paid = fees > 0
    sleep = frame.CryoSleep.eq(True).to_numpy() & ~paid.any(1)
    retail = charges[:, [1, 2]].sum(1)
    personal = charges[:, [0, 3, 4]].sum(1)
    mixed = frame.CryoSleep.eq(False).to_numpy() & (retail > 0.) & (personal > 0.)
    g_sleep = sleep & (deck == 'G')
    f_mixed = mixed & (deck == 'F')
    broad = np.select((sleep, mixed), (0, 1), 2)
    regime = np.select((g_sleep, sleep, f_mixed, mixed), (0, 1, 2, 3), 4)
    grouped = pd.Series(group)
    size = grouped.map(grouped.value_counts()).to_numpy()
    categories = frame[['HomePlanet', 'Destination', 'CryoSleep', 'VIP']].copy()
    categories = categories.assign(deck=deck, side=cabin[2], archetype=broad, regime=regime)
    categories = categories.astype('string').fillna('?').astype('category')
    age = frame.Age.to_numpy()
    for_party = np.column_stack((sleep, mixed, paid, log_charge, np.nan_to_num(age, nan=28.)))
    siblings = (pd.DataFrame(for_party).groupby(grouped).transform('sum').to_numpy() - for_party)
    siblings /= np.maximum(1, size - 1)[:, None]
    total = charges.sum(1)
    numeric = np.column_stack((age, berth, group / 9999., frame.PassengerId.str[5:].astype(int), size, paid.sum(1),
                               log_charge, np.isnan(fees), paid, charges / np.maximum(1., total)[:, None],
                               np.log1p(total), np.log1p(retail), np.log1p(personal),
                               np.log1p(retail) - np.log1p(personal), siblings))
    fields = pd.concat((categories, pd.DataFrame(numeric, index=frame.index).add_prefix('quantity_')), axis=1)
    return fields, broad, regime


def permute_regime(group, broad, regime, seed):
    """Swap labels as entire bookings while maintaining each passenger's broad archetype."""
    by_order = np.lexsort((np.arange(len(group)), broad, group))
    key, counts = np.unique(group[by_order], return_counts=True)
    roster = np.split(by_order, counts.cumsum()[:-1])
    composition = np.stack([np.bincount(broad[rows], minlength=3) for rows in roster])
    _, strata = np.unique(np.column_stack((composition, key // 2500)), axis=0, return_inverse=True)
    rng = np.random.default_rng(seed)
    shuffled = regime.copy()
    for cell in np.unique(strata):
        part = np.flatnonzero(strata == cell)
        for a, b in zip(part, rng.permutation(part), strict=True):
            shuffled[roster[a]] = regime[roster[b]]
    np.testing.assert_array_equal(np.minimum(shuffled // 2, 2), broad)
    np.testing.assert_array_equal(np.bincount(shuffled, minlength=len(CLASSES)), np.bincount(regime, minlength=len(CLASSES)))
    return shuffled


def decode(p, current):
    outcomes = p.reshape(len(current), len(CLASSES), 2)
    in_class = outcomes[np.arange(len(current)), current]
    return np.column_stack((in_class[:, 1] / in_class.sum(1), outcomes[:, :, 1].sum(1)))


def fit(x, train, q, y, group, broad, regime, seed):
    params = dict(learning_rate=.04, num_leaves=15, min_data_in_leaf=40, lambda_l2=5.,
                  deterministic=True, force_col_wise=True, num_threads=1, verbosity=-1, seed=seed)
    tx, qx = x.iloc[train], x.iloc[q]
    plain = lgb.train(params | {'objective': 'binary'}, lgb.Dataset(tx, label=y), num_boost_round=240)
    direct = plain.predict(qx, num_threads=1)
    placebo_t = permute_regime(group[train], broad[train], regime[train], seed + 131)
    placebo_q = permute_regime(group[q], broad[q], regime[q], seed + 137)
    arms = [direct]
    for selected, held in ((placebo_t, placebo_q), (regime[train], regime[q])):
        labels = 2 * selected + y
        np.testing.assert_array_equal(np.unique(labels), np.arange(2 * len(CLASSES)))
        boosting = lgb.train(params | {'objective': 'multiclass', 'num_class': 2 * len(CLASSES)},
                             lgb.Dataset(tx, label=labels), num_boost_round=240)
        arms.append(decode(boosting.predict(qx, num_threads=1), held))
    diagnostics = dict(training_moved=int((placebo_t != regime[train]).sum()),
                       queried_moved=int((placebo_q != regime[q]).sum()),
                       outcomes=np.bincount(2 * regime[train] + y, minlength=2 * len(CLASSES)).reshape(-1, 2).tolist())
    return np.column_stack(arms), diagnostics


def run():
    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{part}.csv', usecols=lambda c: c != 'Name')
                       for part in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(y, frame.Transported.iloc[:n])
    with np.load(CLEAN / 'design.npz') as clean:
        np.testing.assert_array_equal(clean['ids'], ids)
        np.testing.assert_array_equal(clean['y'], y)
        group, reserved, folds = (clean[k] for k in ('group', 'reserved', 'folds'))
    np.testing.assert_array_equal(group, frame.PassengerId.str[:4].astype(int))
    assert reserved[n:].all() and reserved[np.flatnonzero(later)].all()
    x, broad, regime = features(frame.drop(columns='Transported'), group)
    OUT.mkdir(exist_ok=True)
    modes = ARMS + ('clean_tree',) + tuple(f'blend_{arm}' for arm in BLEND)
    predictions = {}
    for tag, fold in zip(TAGS, folds, strict=True):
        probabilities = np.full((len(ids), len(ARMS)), np.nan)
        fitting = []
        for k in range(5):
            train = np.flatnonzero(~reserved[:n] & (fold[:n] != k))
            q = np.flatnonzero(fold == k)
            assert not np.isin(group[train], group[q]).any() and not reserved[train].any()
            probabilities[q], details = fit(x, train, q, y[train], group, broad, regime, seed=17261 + k)
            fitting.append(dict(training=len(train), queried=len(q), fold=k, **details))
        assert np.isfinite(probabilities).all()
        with np.load(CLEAN / f'{tag}.npz') as clean:
            np.testing.assert_array_equal(clean['fold'], fold)
            tree = clean['sources'][:, :2].mean(1)
        blended = (probabilities[:, [ARMS.index(arm) for arm in BLEND]] + tree[:, None]) / 2.
        scores = np.column_stack((probabilities, tree, blended))
        predictions[tag] = scores, fitting
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, fold=fold, regime=regime, probability=scores, modes=modes)
        print('Fitted', tag, flush=True)

    with np.load(HISTORY / 'actions.npz') as old:
        for k, value in (('ids', ids), ('y', y), ('parent', parent)):
            np.testing.assert_array_equal(old[k], value)
        uncovered = known & persistent[:n] & ~old['full'][:n].any(1)
    wrong = y != parent[:n]
    scopes = dict(all=known, later=later, common=known & common[:n], persistent=known & persistent[:n],
                  uncovered=uncovered, later_uncovered=later & uncovered,
                  uncovered_g=uncovered & (regime[:n] == 0) & parent[:n],
                  uncovered_f=uncovered & (regime[:n] == 2) & ~parent[:n])
    for key, value in (('uncovered', 482), ('uncovered_g', 135), ('uncovered_f', 116)):
        assert (scopes[key] & wrong).sum() == value

    def assess(action):
        return {key: count(action[:n], scope, wrong) for key, scope in scopes.items()} | {'test': int(action[n:].sum())}

    reports, actions = {}, []
    for tag, (scores, fitting) in predictions.items():
        decision = scores >= .5
        flags = dict(zip(modes, (decision != parent[:, None]).T, strict=True))
        for prefix in ('', 'blend_'):
            flags[f'{prefix}unique'] = (flags[f'{prefix}real_conditional'] & ~flags[f'{prefix}binary']
                                        & ~flags[f'{prefix}shuffled_conditional'])
            flags[f'{prefix}conditional_only'] = flags[f'{prefix}unique'] & ~flags[f'{prefix}real_marginal']
        actions.append(flags)
        correct = decision[:n] == y[:, None]
        p = scores[:n].clip(.00001, .99999)
        loss = -np.where(y[:, None], np.log(p), np.log1p(-p))
        paired = {}
        for prefix in ('', 'blend_'):
            for control in ('binary', 'shuffled_conditional', 'real_marginal'):
                a, b = modes.index(f'{prefix}real_conditional'), modes.index(f'{prefix}{control}')
                fixed = correct[:, a] & ~correct[:, b]
                harmed = ~correct[:, a] & correct[:, b]
                paired[f'{prefix}real_over_{control}'] = {
                    key: dict(fixed=int((scope & fixed).sum()), harmed=int((scope & harmed).sum()))
                    for key, scope in scopes.items()}
        reports[tag] = dict(correct={key: dict(zip(modes, correct[mask].sum(0).tolist(), strict=True))
                                     for key, mask in scopes.items()},
                            log_loss=dict(zip(modes, loss[known].mean(0).tolist(), strict=True)),
                            late_log_loss=dict(zip(modes, loss[later].mean(0).tolist(), strict=True)),
                            decisions={key: assess(a) for key, a in flags.items()}, paired=paired, fitting=fitting)
        print(tag, 'overall correct', reports[tag]['correct']['all'], 'unique', reports[tag]['decisions']['unique'], flush=True)
    repeated = {name: np.count_nonzero([a[name] for a in actions], axis=0) >= 2 for name in actions[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, parent=parent, y=y, **repeated)
    summary = {name: assess(a) for name, a in repeated.items()}
    REPORT.write_text(json.dumps(dict(reference=59199611, classes=CLASSES, modes=modes,
        parent_correct=int((~wrong & known).sum()), parent_later_correct=int((~wrong & later).sum()),
        scope_rows={k: int(v.sum()) for k, v in scopes.items()},
        scope_errors={k: int((wrong & v).sum()) for k, v in scopes.items()}, splits=reports, repeated=summary,
        method='Fit matched LightGBM ensembles against binary and 10 joint outcome-by-archetype classes. The joint models '
               'predict the passenger outcome either conditional on the observed archetype or by summing over all archetypes. '
               'Keep the broad sleep and billing states in the sham, but swap the G or F deck subtypes between bookings '
               'with identical counts of those states within a 2,500-order interval. Use separate training and query swaps. '
               'The recorded raw fields, including true archetype, are identical across arms. Train and query whole bookings '
               'never overlap. The three native late forecasts share the same full early fit. No historical outcome score '
               'or name is used for fitting. Independent nested raw tree forecasts are used in fixed equal blends. The '
               'actual scored submission and archived actions only enter evaluation. Earlier experiments used aggregate '
               'comparisons on the late cohort.'), indent=2) + '\n')
    print('Repeated', summary, flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
