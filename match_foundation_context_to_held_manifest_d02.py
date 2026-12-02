"""Test frozen TabICL on isolated bookings with outcome-free context matching."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dec02_match_foundation_context'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/match_foundation_context_to_held_manifest_d02.json'
CHECKPOINT = ROOT / 'artifacts/pretrained/tabicl-classifier-v2-20260212.ckpt'
MODEL_SHA = 'bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0'
TAGS = ('reserved-raw-80971', 'booking_contiguous', 'berth_contiguous')
MODES = ('complete', 'random_context', 'matched_context')
CONTEXT_ROWS = 1536
STRATA = ('sleep_no_charge', 'other_no_charge', 'mixed_positive', 'other_positive')


def select_orders(train, codes, sizes, priorities):
    ordering = np.argsort(priorities, kind='stable')
    kept = ordering[:np.argmin(abs(sizes[ordering].cumsum() - CONTEXT_ROWS)) + 1]
    return train[np.isin(codes, kept)]


def choose_contexts(basis, strata, group, train, query, seed):
    rng = np.random.default_rng(seed)
    _, codes, sizes = np.unique(group[train], return_inverse=True, return_counts=True)
    uniform = rng.exponential(size=len(sizes))
    normal = select_orders(train, codes, sizes, uniform)
    scale = basis[train].std(0).clip(.22)
    fields = ((basis - basis[train].mean(0)) / scale).clip(-5, 5)
    matched = {}
    checks = []
    for cell in np.unique(strata[query]):
        target = query[strata[query] == cell]
        packet = np.r_[train, target]
        indicator = np.arange(len(packet)) >= len(train)
        model = LogisticRegression(C=.08, max_iter=300, class_weight='balanced').fit(fields[packet], indicator)
        odds = np.exp(model.decision_function(fields[train])).clip(.16, 5.)
        weights = np.bincount(codes, weights=odds, minlength=len(sizes)) / sizes
        adapted = select_orders(train, codes, sizes, uniform / weights)
        matched[int(cell)] = adapted
        center = fields[target].mean(0)
        checks.append(dict(stratum=STRATA[cell], queries=len(target), matched=len(adapted), random=len(normal),
                           order_overlap=int(np.intersect1d(group[normal], group[adapted]).size),
                           difference_random=float(np.linalg.norm(fields[normal].mean(0) - center)),
                           difference_matched=float(np.linalg.norm(fields[adapted].mean(0) - center))))
    return normal, matched, checks


def worker():
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    import torch
    from tabicl import TabICLClassifier

    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() == MODEL_SHA
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with np.load(OUT / 'design.npz') as packet:
        ids, y, group, reserved, strata, folds, basis = [packet[k] for k in
            ('ids', 'y', 'group', 'reserved', 'strata', 'folds', 'basis')]
    x = pd.read_pickle(OUT / 'fields.pkl')
    n = len(y)

    def evaluate(train, query, seed):
        assert not reserved[train].any()
        assert not np.isin(group[train], group[query]).any()
        model = TabICLClassifier(n_estimators=1, batch_size=1, model_path=CHECKPOINT, allow_auto_download=False,
                                 device='cpu', use_amp=False, use_fa3=False, kv_cache='repr', n_jobs=4,
                                 random_state=seed)
        model.fit(x.iloc[train], y[train])
        chunks = np.array_split(query, max(1, int(np.ceil(len(query) / 1536))))
        return np.concatenate([model.predict_proba(x.iloc[chunk])[:, 1] for chunk in chunks])

    for index, (tag, fold) in enumerate(zip(TAGS, folds, strict=True)):
        for k in range(5):
            train = np.flatnonzero(~reserved[:n] & (fold[:n] != k))
            query = np.flatnonzero(fold == k)
            assert not np.isin(group[train], group[query]).any()
            seed = 6389 + 31 * index + k
            random, matches, checks = choose_contexts(basis, strata, group, train, query, seed)
            sources = dict(complete=train, random_context=random, **{f'context_{cell}': rows for cell, rows in matches.items()})
            path = OUT / f'{tag}_{k}.npz'
            if path.exists():
                with np.load(path) as prior:
                    np.testing.assert_array_equal(prior['query'], query)
                    np.testing.assert_array_equal(prior['ids'], ids[query])
                    np.testing.assert_array_equal(prior['y_complete'], y[train])
                    for name, rows in sources.items():
                        np.testing.assert_array_equal(prior[name], rows)
                    assert prior['p'].shape == (len(query), len(MODES)) and np.isfinite(prior['p']).all()
                continue
            complete_p = evaluate(train, query, seed)
            random_p = evaluate(random, query, seed)
            adapted_p = np.full(len(query), np.nan)
            for cell, source in matches.items():
                window = strata[query] == cell
                adapted_p[window] = evaluate(source, query[window], seed)
            predictions = np.column_stack((complete_p, random_p, adapted_p))
            assert np.isfinite(predictions).all()
            np.savez_compressed(path, ids=ids[query], query=query, y_complete=y[train], p=predictions,
                                diagnostics=json.dumps(checks), **sources)
            print(tag, k, len(train), len(query), flush=True)


def run():
    from age_hazard_evidence_n29 import FEES, count
    from conditional_spending_tabicl_n28 import raw13
    from paired_view_interactions_n28 import matrices
    from rebuild_reserved_order_models_d02 import OUT as TREES
    from route_archived_corrections_on_later_bookings_d02 import OUT as HISTORY
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{part}.csv', usecols=lambda field: field != 'Name')
                       for part in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(y, frame.Transported.iloc[:n])
    with np.load(TREES / 'design.npz') as saved:
        np.testing.assert_array_equal(ids, saved['ids'])
        np.testing.assert_array_equal(y, saved['y'])
        group, reserved, folds = [saved[k] for k in ('group', 'reserved', 'folds')]
    assert reserved[n:].all() and np.isin(group, group[:n][later])[~reserved].sum() == 0
    fields = frame.drop(columns='Transported')
    basis = np.column_stack(matrices(fields))
    marks = frame[FEES].gt(0).to_numpy()
    paid = marks.any(1)
    mixed = marks[:, [1, 2]].any(1) & marks[:, [0, 3, 4]].any(1)
    asleep = frame.CryoSleep.eq(True).to_numpy()
    strata = np.select([asleep & ~paid, ~paid, mixed], [0, 1, 2], 3)
    OUT.mkdir(exist_ok=True)
    raw13(fields).to_pickle(OUT / 'fields.pkl')
    np.savez_compressed(OUT / 'design.npz', ids=ids, y=y, group=group, reserved=reserved, strata=strata, folds=folds, basis=basis)
    subprocess.run([str(ROOT / '.venv-tabpfn/bin/python'), __file__, 'worker'], check=True)

    with np.load(HISTORY / 'actions.npz') as previous:
        for key, value in (('ids', ids), ('y', y), ('parent', parent)):
            np.testing.assert_array_equal(previous[key], value)
        uncovered = ~previous['full'].any(1)
    wrong = y != parent[:n]
    tests = dict(all=known, later=later, common=known & common[:n], persistent=known & persistent[:n],
                 uncovered=known & persistent[:n] & uncovered[:n])
    tests |= {stratum: known & (strata[:n] == i) for i, stratum in enumerate(STRATA)}
    assert (wrong & tests['uncovered']).sum() == 482

    def measure(flag):
        return {key: count(flag[:n], scope, wrong) for key, scope in tests.items()} | {'test': int(flag[n:].sum())}

    results, choices = {}, []
    channels = MODES + ('trees', 'trees_complete', 'trees_random', 'trees_matched')
    for tag, fold in zip(TAGS, folds, strict=True):
        scores = np.full((len(ids), 3), np.nan)
        matching = {}
        for k in range(5):
            q = np.flatnonzero(fold == k)
            with np.load(OUT / f'{tag}_{k}.npz') as packet:
                np.testing.assert_array_equal(ids[q], packet['ids'])
                np.testing.assert_array_equal(q, packet['query'])
                scores[q] = packet['p']
                matching[str(k)] = json.loads(str(packet['diagnostics']))
        with np.load(TREES / f'{tag}.npz') as previous:
            np.testing.assert_array_equal(previous['fold'], fold)
            tree = previous['probability'][:, 1]
        probabilities = np.column_stack((scores, tree, .65 * tree[:, None] + .35 * scores))
        assert np.isfinite(probabilities).all()
        changes = ((probabilities >= .5) != parent[:, None]).T
        full, random, match, tree_moves, mix_full, mix_random, mix_match = changes
        actions = dict(zip(channels, changes, strict=True),
                       matched_only=match & ~full & ~random,
                       added_by_matching=mix_match & ~tree_moves & ~mix_full & ~mix_random,
                       added_by_foundation=mix_full & ~tree_moves & full)
        choices.append(actions)
        results[tag] = dict(correct={key: dict(zip(channels, (((probabilities[:n] >= .5) == y[:, None]) &
                            scope[:, None]).sum(0).tolist(), strict=True)) for key, scope in tests.items()},
                            actions={key: measure(flag) for key, flag in actions.items()}, context=matching)
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, parent=parent, y=y, probabilities=probabilities, **actions)
        print(tag, results[tag]['correct']['all'], results[tag]['actions']['added_by_matching']['later'], flush=True)
    repeated = {key: np.count_nonzero([act[key] for act in choices], axis=0) >= 2 for key in choices[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, parent=parent, y=y, **repeated)
    counts = {key: measure(flag) for key, flag in repeated.items()}
    REPORT.write_text(json.dumps(dict(reference=59199611, checkpoint=MODEL_SHA, context_rows=CONTEXT_ROWS,
        scopes={k: dict(rows=int(s.sum()), errors=int((s & wrong).sum())) for k, s in tests.items()},
        splits=results, repeated=counts, method='Reuse the isolated outer booking plan from the rebuilt baseline. '
        'TabICL is frozen with an identical feature schema, checkpoint, and seed for all arms, with no outcomes from '
        'reserved or query bookings in any context. Compare a complete context, a uniformly sampled whole-booking '
        'context and approximately the same-size context sampled with profile-specific importance weights. The weights '
        'are derived by distinguishing each unlabeled query receipt stratum from all eligible early context records '
        'using only visible attributes. All booking selections in an outer fold share the same random ordering noise. '
        'Use fixed 35% and 65% weights for TabICL and the isolated baseline stack. The retrospective parent and '
        'uncovered cohort are used to measure and do not enter the classifiers or context selection.'), indent=2) + '\n')
    print('repeated', {name: (m['all'], m['later'], m['uncovered'], m['test']) for name, m in counts.items()}, flush=True)


if __name__ == '__main__':
    with threadpool_limits(4 if sys.argv[1:] == ['worker'] else 1):
        if sys.argv[1:] == ['worker']:
            worker()
        else:
            run()
