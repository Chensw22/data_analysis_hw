"""Learn when to retain or override a clean prediction under several utility objectives."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dec02_three_action_repair_policy'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/learn_three_action_repair_policy_d02.json'
TAGS = ('reserved-raw-80971', 'booking_contiguous', 'berth_contiguous')
MODES = ('proper', 'pooled_net_gain', 'shuffled_robust_gain', 'cohort_robust_gain')


def predict_references(frame, ids, y, group, reserved, folds):
    import lightgbm as lgb
    from catboost import CatBoostClassifier

    from blind_neural_kernel_benchmark_d01 import allocation
    from rebuild_reserved_order_models_d02 import source_fields

    cat, categorical, x, _, _ = source_fields(frame)
    for j, (tag, fold) in enumerate(zip(TAGS, folds, strict=True)):
        inner = allocation(group, tag + '-repair-policy-reference-53877', 3)
        for k in range(5):
            train = np.flatnonzero(~reserved[:len(y)] & (fold[:len(y)] != k))
            query = np.flatnonzero(fold == k)
            assert not np.isin(group[train], group[query]).any()
            path = OUT / f'{tag}_{k}_references.npz'
            if path.exists():
                with np.load(path) as old:
                    for key, value in [('ids', ids), ('train', train), ('query', query), ('bank', inner), ('y_train', y[train])]:
                        np.testing.assert_array_equal(old[key], value)
                    assert np.isfinite(old['train_scores']).all() and np.isfinite(old['query_scores']).all()
                continue
            train_scores = np.full((len(train), 2), np.nan)
            query_scores = []
            for h in range(3):
                has = inner[train] == h
                source, held = train[~has], train[has]
                assert not reserved[source].any() and not np.isin(group[source], group[np.r_[held, query]]).any()
                tree = lgb.LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=.045, min_child_samples=45,
                                          reg_lambda=5, n_jobs=1, verbosity=-1, deterministic=True, force_col_wise=True)
                ordered = CatBoostClassifier(iterations=300, depth=5, learning_rate=.065, l2_leaf_reg=7,
                                             cat_features=categorical, thread_count=2, random_seed=9733 + 31*j + 3*k + h,
                                             verbose=False, allow_writing_files=False)
                to_score = np.r_[held, query]
                p = np.column_stack((tree.fit(x[source], y[source]).predict_proba(x[to_score])[:, 1],
                                     ordered.fit(cat.iloc[source], y[source]).predict_proba(cat.iloc[to_score])[:, 1]))
                train_scores[has] = p[:len(held)]
                query_scores.append(p[len(held):])
            assert np.isfinite(train_scores).all()
            np.savez_compressed(path, ids=ids, train=train, query=query, y_train=y[train], bank=inner,
                                train_scores=train_scores, query_scores=np.mean(query_scores, axis=0))
        print('independent references', tag, flush=True)


def make_placebo(cells, reference, labels, seed):
    rng = np.random.default_rng(seed)
    encoded = 4 * labels + 2 * reference[:, 0] + reference[:, 1]
    shuffled = cells.copy()
    for kind in np.unique(encoded):
        rows = np.flatnonzero(encoded == kind)
        shuffled[rows] = rng.permutation(cells[rows])
        np.testing.assert_array_equal(np.bincount(cells[rows]), np.bincount(shuffled[rows]))
    return shuffled


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(OUT / 'design.npz') as z:
        ids, y, x, group, reserved, cells = [z[k] for k in ('ids','y','x','group','reserved','cells')]
    for j, tag in enumerate(TAGS):
        scores = np.full((len(ids), len(MODES), 3), np.nan)
        anchor = np.full((len(ids), 2), np.nan)
        for k in range(5):
            with np.load(OUT / f'{tag}_{k}_references.npz') as z:
                for key, expected in [('ids', ids), ('y_train', y[z['train']])]:
                    np.testing.assert_array_equal(z[key], expected)
                train, query, ref, query_ref = [z[key] for key in ('train','query','train_scores','query_scores')]
            assert not reserved[train].any() and not np.isin(group[train], group[query]).any()
            standard = ((x - x[train].mean(0)) / x[train].std(0).clip(.15)).clip(-6., 6.)
            t = torch.tensor(np.column_stack((standard[train], (ref - .5) * 3.)), dtype=torch.float32)
            q = torch.tensor(np.column_stack((standard[query], (query_ref - .5) * 3.)), dtype=torch.float32)
            labels = torch.tensor(y[train], dtype=torch.float32)
            base_class = ref >= .5
            correct = torch.tensor(base_class == y[train, None], dtype=torch.float32)
            value = torch.stack((1. - labels, labels), dim=1)[:, None, :] - correct[:, :, None]
            ref_mean = torch.tensor(ref.mean(1), dtype=torch.float32)
            seed = 14513 + 17*j + k
            shuffled = make_placebo(cells[train], base_class, y[train].astype(np.int8), seed)
            designs = []
            for codes in (shuffled, cells[train]):
                groups = F.one_hot(torch.tensor(codes)).float()
                mass = groups.sum(0)
                enough = mass >= 35.
                groups = groups[:, enough] / mass[enough]
                weights = mass[enough].sqrt()
                designs.append((groups, torch.log(weights/weights.sum()/2)))
            for mode in range(len(MODES)):
                torch.manual_seed(seed)
                model = nn.Sequential(nn.Linear(t.shape[1], 48), nn.LayerNorm(48), nn.SiLU(), nn.Linear(48, 24),
                                      nn.SiLU(), nn.Linear(24, 3))
                nn.init.zeros_(model[-1].weight)
                with torch.no_grad():
                    model[-1].bias.copy_(torch.tensor([1.2, 0., 0.]))
                optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.03)
                snapshots = []
                for step in range(160):
                    logits = model(t)
                    actions = logits.softmax(1)
                    p = actions[:, 0] * ref_mean + .001 * actions[:, 1] + .999 * actions[:, 2]
                    proper = F.binary_cross_entropy(p.clamp(.00001, .99999), labels)
                    turnover = actions[:, 1:].sum(1).mean()
                    loss = proper + .025 * turnover + .010 * logits.square().mean()
                    if mode:
                        gain = (actions[:, None, 1:] * value).sum(2)
                        loss = loss - .65 * gain.mean()
                        if mode >= 2:
                            design, log_weight = designs[mode - 2]
                            by_cell = (design.T @ gain).T
                            # The negative exponential weights proxy/cohort pairs near the worst gain.
                            shortfall = .085 * torch.logsumexp((log_weight - by_cell / .085).flatten(), 0)
                            loss = loss + .80 * shortfall
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    if step in (79, 119, 159):
                        with torch.no_grad():
                            snapshots.append(model(q).softmax(1).numpy())
                scores[query, mode] = np.mean(snapshots, axis=0)
            anchor[query] = query_ref
        assert np.isfinite(scores).all() and np.isfinite(anchor).all()
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, scores=scores, anchor=anchor)
        print('learned policies', tag, flush=True)


def run():
    import pandas as pd

    from age_hazard_evidence_n29 import FEES, count
    from paired_view_interactions_n28 import matrices
    from rebuild_reserved_order_models_d02 import OUT as CLEAN
    from route_archived_corrections_on_later_bookings_d02 import OUT as HISTORY
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{part}.csv', usecols=lambda field: field != 'Name')
                       for part in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(y, frame.Transported.iloc[:n])
    fields = frame.drop(columns='Transported')
    with np.load(CLEAN / 'design.npz') as z:
        np.testing.assert_array_equal(z['ids'], ids)
        np.testing.assert_array_equal(z['y'], y)
        group, reserved, folds = [z[k] for k in ('group','reserved','folds')]
    assert reserved[np.flatnonzero(later)].all() and reserved[n:].all()
    paid = frame[FEES].gt(0).to_numpy()
    anyone = paid.any(1)
    mixed = paid[:, [1, 2]].any(1) & paid[:, [0, 3, 4]].any(1)
    asleep = frame.CryoSleep.eq(True).to_numpy()
    profile = np.select((asleep & ~anyone, ~anyone, mixed), (0, 1, 2), 3)
    solo = np.bincount(group)[group] == 1
    cells = 2 * profile + ~solo
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'design.npz', ids=ids, y=y, group=group, reserved=reserved, cells=cells,
                        x=np.column_stack(matrices(fields)), folds=folds)
    predict_references(fields, ids, y, group, reserved, folds)
    subprocess.run([str(ROOT / '.venv-neural/bin/python'), __file__, 'worker'], check=True)

    with np.load(HISTORY / 'actions.npz') as archive:
        for key, value in (('ids', ids), ('y', y), ('parent', parent)):
            np.testing.assert_array_equal(archive[key], value)
        uncovered = ~archive['full'].any(1)
    wrong = y != parent[:n]
    scopes = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=later,
                  uncovered=known & persistent[:n] & uncovered[:n], solo_asleep=known & solo[:n] & (profile[:n] == 0),
                  solo_mixed=known & solo[:n] & (profile[:n] == 2))
    assert (scopes['uncovered'] & wrong).sum() == 482

    def measure(flag):
        return {key: count(flag[:n], scope, wrong) for key, scope in scopes.items()} | {'test': int(flag[n:].sum())}

    choices, results = [], {}
    for tag in TAGS:
        with np.load(OUT / f'{tag}.npz') as z:
            np.testing.assert_array_equal(z['ids'], ids)
            np.testing.assert_array_equal(z['y'], y)
            probabilities, anchor = z['scores'], z['anchor']
        action = probabilities.argmax(2)
        incumbent = anchor.mean(1) >= .5
        options = dict(zip(MODES, ((action != 0) & ((action == 2) != parent[:, None])).T, strict=True))
        options['actual_only'] = options['cohort_robust_gain'] & ~np.column_stack([options[m] for m in MODES[:3]]).any(1)
        choices.append(options)
        with_policy = np.where(action != 0, action == 2, incumbent[:, None])
        results[tag] = dict(proxy_correct=int(((incumbent[:n] == y) & known).sum()),
                            clean_with_policy=dict(zip(MODES, ((with_policy[:n] == y[:, None]) & known[:, None]).sum(0).tolist())),
                            later_clean_with_policy=dict(zip(MODES, ((with_policy[:n] == y[:, None]) & later[:, None]).sum(0).tolist())),
                            later_proxy_correct=int(((incumbent[:n] == y) & later).sum()),
                            actions={key: measure(flag) for key, flag in options.items()})
        print(tag, results[tag]['proxy_correct'], results[tag]['clean_with_policy'], results[tag]['actions']['actual_only']['later'],
              flush=True)
    repeated = {key: np.count_nonzero([v[key] for v in choices], axis=0) >= 2 for key in choices[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    counts = {key: measure(flag) for key, flag in repeated.items()}
    REPORT.write_text(json.dumps(dict(reference=59199611, sample_count=int(known.sum()), splits=results, repeated=counts,
        method='Take retain, set false or set true as mutually exclusive actions. The proper-loss model learns an action '
               'mixture by minimizing binary log loss. Other arms additionally optimize expected hard-decision '
               'gain under two separately trained held-order references, treating every correction and newly wrong '
               'answer as equal in magnitude. Robust gain emphasizes the lower tail across receipt, sleep and party groups. '
               'A permuted control preserves each subgroup size and both reference decisions and labels jointly. Every '
               'proxy and policy excludes entire reserved and queried bookings. The scored release and historical coverage '
               'are only used to measure the impact of the learned actions, and never enter features or rewards.'), indent=2) + '\n')
    print('repeated', counts, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['worker']:
        worker()
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            run()
