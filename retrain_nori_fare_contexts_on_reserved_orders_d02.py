"""Evaluate frozen Nori with separate raw and fare-derived contexts on isolated bookings."""
import gc
import json
import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dec02_retrain_nori_fare_contexts'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/retrain_nori_fare_contexts_on_reserved_orders_d02.json'
TAGS = ('reserved-raw-80971', 'booking_contiguous', 'berth_contiguous')
METHODS = ('nori_raw', 'nori_fare', 'clean_trees', 'trees_and_raw', 'trees_and_fare')
CONTEXT = 3072


def support_rows(train, group, seed):
    orders, counts = np.unique(group[train], return_counts=True)
    permutation = np.random.default_rng(seed).permutation(len(orders))
    distance = np.abs(counts[permutation].cumsum() - CONTEXT)
    picked = orders[permutation[:np.argmin(distance) + 1]]
    return train[np.isin(group[train], picked)]


def source_data():
    return pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{part}.csv', usecols=lambda c: c != 'Name')
                      for part in ('train', 'test')], ignore_index=True)


def worker(full_context=False):
    from nori_booking_regression_n26 import CACHE, SHA, WHL, design
    from nori_fare_party_n26 import features, predictor

    torch, regressor = predictor()
    config = CACHE / 'one_member.json'
    frozen = CACHE / 'lib/synthefy_nori/configs/default_inference.json'
    assert json.loads(config.read_text()) == json.loads(frozen.read_text())[:1]
    with np.load(OUT / 'design.npz') as z:
        ids, y, group, reserved, folds = [z[k] for k in ('ids','y','group','reserved','folds')]
    n = len(y)
    raw = source_data()
    np.testing.assert_array_equal(raw.PassengerId, ids)
    raw = raw.drop(columns='Transported')

    def infer(matrix, train, query, seed):
        np.random.seed(seed)
        torch.manual_seed(seed)
        model = regressor(model_path=str(CACHE/'nori.pt'), model='nori-6m', device='cpu', inference_config=str(config),
                          categorical_columns=[], augmentations=())
        model.fit(matrix[train], y[train].astype(float))
        probabilities = np.asarray(model.predict(matrix[query]), dtype=float).ravel()
        assert len(probabilities) == len(query) and np.isfinite(probabilities).all()
        del model
        gc.collect()
        return probabilities

    # Process the reserved sample first so its fixed check is available early.
    tasks = [(k, j) for k in (4, 0, 1, 2, 3) for j in range(len(TAGS))]
    for k, j in ([(4, 0)] if full_context else tasks):
        tag, fold = TAGS[j], folds[j]
        available = np.flatnonzero(~reserved[:n] & (fold[:n] != k))
        query = np.flatnonzero(fold == k)
        seed = 11971 + 41 * j + 7 * k
        train = available if full_context else support_rows(available, group, seed)
        assert not reserved[train].any() and not np.isin(group[train], group[query]).any()
        np.testing.assert_array_equal(train, available[np.isin(group[available], group[train])])
        assert full_context or abs(len(train) - CONTEXT) < 8
        name = 'full_reserved' if full_context else f'{tag}_{k}'
        path = OUT / f'{name}.npz'
        if path.exists():
            with np.load(path) as old:
                for key, value in [('ids', ids[query]), ('train', train), ('query', query), ('labels', y[train])]:
                    np.testing.assert_array_equal(old[key], value)
                assert str(old['checkpoint']) == SHA and str(old['wheel']) == WHL
                assert str(old['recipe']) == config.read_text()
                assert old['prediction'].shape == (len(query), 2) and np.isfinite(old['prediction']).all()
            continue
        ready = monotonic()
        base = design(raw, group, train)
        all_other = np.flatnonzero(~np.isin(group, group[train]))
        # Include other unlabeled records in feature transformation, since the legacy builder checks them.
        # The charge-density fits see only training-booking fields, and all peer averages stay within an order.
        fare, _, _, present = features(raw, group, train, all_other)
        with_fare = np.column_stack((base, fare)).astype(np.float32)
        outputs, seconds = [], []
        for arm, features_matrix in (('raw', base), ('fare', with_fare)):
            started = monotonic()
            outputs.append(infer(features_matrix, train, query, seed))
            seconds.append(monotonic() - started)
            print(name, arm, len(train), len(query), round(seconds[-1], 1), flush=True)
        np.savez_compressed(path, ids=ids[query], train=train, query=query, labels=y[train],
                            prediction=np.column_stack(outputs), seconds=seconds, checkpoint=SHA, wheel=WHL,
                            recipe=config.read_text(), fare_evidence=present[query], elapsed=monotonic()-ready)


def run():
    from age_hazard_evidence_n29 import FEES, count
    from rebuild_reserved_order_models_d02 import OUT as CLEAN
    from route_archived_corrections_on_later_bookings_d02 import OUT as HISTORY
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    with np.load(CLEAN/'design.npz') as z:
        np.testing.assert_array_equal(z['ids'], ids)
        np.testing.assert_array_equal(z['y'], y)
        group, reserved, folds = [z[k] for k in ('group','reserved','folds')]
    assert reserved[n:].all() and reserved[np.flatnonzero(later)].all()
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'design.npz', ids=ids, y=y, group=group, reserved=reserved, folds=folds)
    for stage in ('worker', 'worker-full'):
        subprocess.run([str(ROOT/'.venv-tabpfn/bin/python'), __file__, stage], check=True)

    raw = source_data()
    np.testing.assert_array_equal(ids, raw.PassengerId)
    np.testing.assert_array_equal(y, raw.Transported.iloc[:n])
    with np.load(HISTORY/'actions.npz') as archive:
        for key, value in [('ids', ids), ('y', y), ('parent', parent)]:
            np.testing.assert_array_equal(archive[key], value)
        residual = persistent & ~archive['full'].any(1)
    observed = raw[FEES].gt(0).to_numpy()
    sleep = raw.CryoSleep.eq(True).to_numpy() & ~observed.any(1)
    mixed = raw.CryoSleep.eq(False).to_numpy() & observed[:, [1, 2]].any(1) & observed[:, [0, 3, 4]].any(1)
    deck = raw.Cabin.str.split('/', expand=True)[0].to_numpy(str)
    scope = dict(all=known, later=later, common=known & common[:n], persistent=known & persistent[:n],
                 uncovered=known & residual[:n],
                 uncovered_g=known & (residual & sleep & (deck == 'G') & parent)[:n],
                 uncovered_f=known & (residual & mixed & (deck == 'F') & ~parent)[:n])
    wrong = y != parent[:n]
    assert (scope['uncovered'] & wrong).sum() == 482

    def assess(flag):
        return {name: count(flag[:n], mask, wrong) for name, mask in scope.items()} | {'test': int(flag[n:].sum())}

    result, candidates, hold_sources = {}, [], []
    for tag, fold in zip(TAGS, folds, strict=True):
        probability = np.full((len(ids), 2), np.nan)
        details = []
        for k in range(5):
            with np.load(OUT/f'{tag}_{k}.npz') as z:
                train, query = z['train'], z['query']
                np.testing.assert_array_equal(z['ids'], ids[query])
                np.testing.assert_array_equal(query, np.flatnonzero(fold==k))
                np.testing.assert_array_equal(z['labels'], y[train])
                assert not reserved[train].any() and not np.isin(group[train], group[query]).any()
                probability[query] = z['prediction']
                details.append(dict(booking_fold=k, context=len(train), queries=len(query), seconds=z['seconds'].tolist()))
                if k == 4:
                    hold_sources.append(group[train])
        assert np.isfinite(probability).all()
        with np.load(CLEAN/f'{tag}.npz') as z:
            np.testing.assert_array_equal(z['fold'], fold)
            baseline = z['probability'][:, 1]
        blend = .55 * baseline[:, None] + .45 * probability.clip(.001, .999)
        scores = np.column_stack((probability, baseline, blend))
        moves = (scores >= .5) != parent[:, None]
        actions = dict(zip(METHODS, moves.T, strict=True))
        actions['fare_only'] = moves[:, 1] & ~moves[:, 0] & ~moves[:, 2]
        actions['blend_fare_only'] = moves[:, 4] & ~moves[:, 3] & ~moves[:, 2]
        candidates.append(actions)
        correct = (scores[:n] >= .5) == y[:, None]
        result[tag] = dict(correct={k: dict(zip(METHODS, correct[mask].sum(0).tolist(), strict=True)) for k,mask in scope.items()},
                           actions={key: assess(flag) for key, flag in actions.items()}, fitting=details)
        np.savez_compressed(OUT/f'{tag}_aligned.npz', ids=ids, y=y, parent=parent, probabilities=scores, **actions)
        print(tag, result[tag]['correct']['all'], result[tag]['actions']['blend_fare_only']['later'], flush=True)
    repeated = {key: np.count_nonzero([p[key] for p in candidates], axis=0) >= 2 for key in candidates[0]}
    metrics = {name: assess(x) for name, x in repeated.items()}
    np.savez_compressed(OUT/'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    overlap = {f'{TAGS[i]}:{TAGS[j]}': int(np.intersect1d(hold_sources[i],hold_sources[j]).size)
               for i in range(len(TAGS)) for j in range(i+1,len(TAGS))}
    with np.load(OUT/'full_reserved.npz') as large, np.load(CLEAN/f'{TAGS[0]}.npz') as clean:
        q, t = large['query'], large['train']
        np.testing.assert_array_equal(q, np.flatnonzero(reserved))
        np.testing.assert_array_equal(t, np.flatnonzero(~reserved[:n]))
        np.testing.assert_array_equal(large['ids'], ids[q])
        np.testing.assert_array_equal(large['labels'], y[t])
        assert not np.isin(group[q], group[t]).any()
        nori = large['prediction']
        reference = clean['probability'][q, 1]
        compare = np.column_stack((nori, reference, .55 * reference[:, None] + .45 * nori.clip(.001, .999)))
        full_support = dict(context=len(t), queries=len(q), seconds=large['seconds'].tolist())
    held = q < n
    held[held] = later[q[held]]
    correct = (compare[held] >= .5) == y[q[held], None]
    full_support['later_correct'] = dict(zip(METHODS, correct.sum(0).tolist(), strict=True))
    full_support['later_parent_correct'] = int((y[q[held]] == parent[q[held]]).sum())
    changed = (compare >= .5) != parent[q, None]
    extra = changed[:, 4] & ~changed[:, 3] & ~changed[:, 2]
    footprint = np.zeros(len(ids), bool)
    footprint[q] = extra
    full_support['blend_fare_only'] = assess(footprint)
    REPORT.write_text(json.dumps(dict(reference=59199611, support_budget=CONTEXT,
        scope_errors={key: int((mask & wrong).sum()) for key, mask in scope.items()}, reserved_context_overlap=overlap,
        full_reserved=full_support, splits=result, repeated=metrics, method='Rebuild raw Nori and fare-inferred deck features offline. Compare the same '
        '3,072-row whole-order context for both arms inside each outer fold. Stratified charge densities are estimated '
        'anew from other eligible bookings, using no outcome in those features. Both see the same complete held query '
        'batch to control for inference configuration. The tree blend '
        'has fixed weights and uses independently rebuilt predictions with the same reservation policy. The late and '
        'test reserve use separate support draws; draws overlap and are not independent labeled evaluations. Also run one '
        'full-context scale check on the same labeled reserve. Compare '
        'with the historical incumbent only after fitting.'), indent=2) + '\n')
    print('repeated', {name: (q['all'], q['later'], q['uncovered'], q['test']) for name, q in metrics.items()}, flush=True)
    print('full context', full_support, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] in (['worker'], ['worker-full']):
        worker(full_context=sys.argv[1:] == ['worker-full'])
    else:
        run()
