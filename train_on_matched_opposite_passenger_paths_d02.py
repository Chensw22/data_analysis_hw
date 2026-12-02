"""Train on balanced opposite-outcome paths that preserve observed passenger states."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dec02_matched_opposite_passenger_paths'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/train_on_matched_opposite_passenger_paths_d02.json'
TAGS = ('reserved-raw-80971', 'booking_contiguous', 'berth_contiguous')
MODES = ('ordinary', 'matched_ranking', 'rewired_paths', 'matched_paths')
DISALLOWED = 1.e8


def paired_indices(numeric, stratum, group, y, train, seed):
    rng = np.random.default_rng(seed)
    real, placebo = [], []
    normalizer = numeric[train].std(0).clip(.15)
    comparable = numeric / normalizer
    for code in np.unique(stratum[train]):
        rows = train[stratum[train] == code]
        negative, positive = rows[~y[rows]], rows[y[rows]]
        if not len(negative) or not len(positive):
            continue
        cost = cdist(comparable[negative], comparable[positive], 'sqeuclidean')
        eligible = group[negative, None] != group[positive]
        a, b = linear_sum_assignment(np.where(eligible, cost, DISALLOWED))
        keep = eligible[a, b]
        left, right = negative[a[keep]], positive[b[keep]]
        if not len(left):
            continue
        real.append(np.column_stack((left, right)))
        allowed = group[left, None] != group[right]
        u, v = linear_sum_assignment(np.where(allowed, rng.random(allowed.shape), DISALLOWED))
        assert allowed[u, v].all()
        placebo.append(np.column_stack((left[u], right[v])))
    true, sham = np.concatenate(real), np.concatenate(placebo)
    assert len(np.unique(true)) == 2 * len(true)
    for pairs in (true, sham):
        assert (stratum[pairs[:, 0]] == stratum[pairs[:, 1]]).all()
        assert (group[pairs[:, 0]] != group[pairs[:, 1]]).all()
        assert (~y[pairs[:, 0]] & y[pairs[:, 1]]).all()
    np.testing.assert_array_equal(np.sort(true, axis=0), np.sort(sham, axis=0))

    def distance(pairs):
        return ((comparable[pairs[:, 0]] - comparable[pairs[:, 1]])**2).sum(1).mean()

    return true, sham, [float(distance(x)) for x in (true, sham)]


def fields(frame):
    import pandas as pd

    from age_hazard_evidence_n29 import FEES
    from paired_view_interactions_n28 import matrices

    cabin = frame.Cabin.str.split('/', expand=True)
    booking = frame.PassengerId.str[:4]
    size = booking.map(booking.value_counts()).to_numpy()
    meta = frame[['HomePlanet', 'Destination', 'CryoSleep', 'VIP']].copy()
    meta['deck'] = cabin[0]
    meta['side'] = cabin[2]
    meta['solo'] = size == 1
    meta['age_not_observed'] = frame.Age.isna()
    paid = frame[FEES].gt(0).to_numpy()
    absent = frame[FEES].isna().to_numpy()
    paid_mask = paid @ (1 << np.arange(len(FEES)))
    absent_mask = absent @ (1 << np.arange(len(FEES)))
    stratum = meta.assign(payment=paid_mask, missing_charge=absent_mask).groupby(
        list(meta.columns) + ['payment', 'missing_charge'], dropna=False, sort=False).ngroup().to_numpy()
    separate = np.c_[pd.get_dummies(meta.astype('string').fillna('?'), dtype=float), paid, absent]
    age = frame.Age.fillna(28).to_numpy() / 35
    berth = pd.to_numeric(cabin[1]).fillna(-100).to_numpy() / 900
    charged = np.log1p(frame[FEES].fillna(0).to_numpy()) / 6
    party = matrices(frame)[-1]
    numeric = np.column_stack((age, berth, charged, party))
    assert np.isfinite(numeric).all()
    return separate, numeric, stratum


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(OUT/'design.npz') as z:
        ids, y, group, reserved, folds, fixed, numeric, stratum = [z[k] for k in
            ('ids', 'y', 'group', 'reserved', 'folds', 'fixed', 'numeric', 'stratum')]
    label = torch.tensor(y, dtype=torch.float32)
    n = len(y)
    for j, (tag, fold) in enumerate(zip(TAGS, folds, strict=True)):
        score = np.full((len(ids), len(MODES)), np.nan)
        diagnostics = []
        for k in range(5):
            train = np.flatnonzero(~reserved[:n] & (fold[:n] != k))
            query = np.flatnonzero(fold == k)
            assert not reserved[train].any() and not np.isin(group[train], group[query]).any()
            seed = 11369 + 17 * j + k
            matched, rewired, distance = paired_indices(numeric, stratum, group, y, train, seed)
            features = np.column_stack((fixed, numeric))
            x = torch.tensor(((features - features[train].mean(0)) / features[train].std(0).clip(.15)).clip(-5, 5),
                             dtype=torch.float32)
            torch.testing.assert_close(x[matched[:, 0], :fixed.shape[1]], x[matched[:, 1], :fixed.shape[1]])
            torch.testing.assert_close(x[rewired[:, 0], :fixed.shape[1]], x[rewired[:, 1], :fixed.shape[1]])
            diagnostics.append(dict(fold=k, pairs=len(matched), squared_distance=distance,
                                    same_pairs=int((matched == rewired).all(1).sum())))
            np.savez_compressed(OUT/f'{tag}_{k}_pairing.npz', train=train, query=query, true=matched, placebo=rewired)
            for mode in range(len(MODES)):
                torch.manual_seed(seed)
                people = np.random.default_rng(seed)
                samples = np.random.default_rng(seed + 55)
                pairs = rewired if mode == 2 else matched
                model = nn.Sequential(nn.Linear(x.shape[1], 50), nn.LayerNorm(50), nn.SiLU(),
                                      nn.Linear(50, 29), nn.SiLU(), nn.Linear(29, 1))
                optimizer = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=.032)
                predictions = []
                for epoch in range(26):
                    for batch in np.array_split(people.permutation(train), int(np.ceil(len(train)/240))):
                        z = model(x[batch]).flatten()
                        loss = F.binary_cross_entropy_with_logits(z, label[batch])
                        if mode:
                            a, b = pairs[samples.integers(len(pairs), size=128)].T
                            if mode == 1:
                                delta = (model(x[b]) - model(x[a])).flatten()
                                supplement = F.softplus(-delta).mean()
                            else:
                                amount = torch.tensor(samples.uniform(.15, .85, len(a)), dtype=torch.float32)
                                mid = torch.lerp(x[a], x[b], amount[:, None])
                                supplement = F.binary_cross_entropy_with_logits(model(mid).flatten(), amount)
                            loss = loss + .65 * supplement
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    if epoch in (15, 20, 25):
                        with torch.no_grad():
                            predictions.append(model(x[query]).sigmoid().flatten().numpy())
                score[query, mode] = np.mean(predictions, axis=0)
        assert np.isfinite(score).all()
        np.savez_compressed(OUT/f'{tag}.npz', ids=ids, y=y, p=score, fold=fold, matching=json.dumps(diagnostics))
        print('fitted', tag, flush=True)


def run():
    import pandas as pd

    from age_hazard_evidence_n29 import FEES, count
    from rebuild_reserved_order_models_d02 import OUT as CLEAN
    from route_archived_corrections_on_later_bookings_d02 import OUT as HISTORY
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/f'{part}.csv', usecols=lambda field: field != 'Name')
                       for part in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    np.testing.assert_array_equal(frame.Transported.iloc[:n], y)
    fixed, numeric, stratum = fields(frame.drop(columns='Transported'))
    with np.load(CLEAN/'design.npz') as expected:
        np.testing.assert_array_equal(expected['ids'], ids)
        np.testing.assert_array_equal(expected['y'], y)
        group, reserved, folds = [expected[k] for k in ('group','reserved','folds')]
    assert reserved[n:].all() and reserved[np.flatnonzero(later)].all()
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'design.npz', ids=ids, y=y, group=group, reserved=reserved, folds=folds,
                        fixed=fixed, numeric=numeric, stratum=stratum)
    subprocess.run([str(ROOT/'.venv-neural/bin/python'), __file__, 'worker'], check=True)

    with np.load(HISTORY/'actions.npz') as previous:
        for key, value in [('ids', ids), ('y', y), ('parent', parent)]:
            np.testing.assert_array_equal(previous[key], value)
        uncovered = ~previous['full'].any(1)
    wrong = y != parent[:n]
    p = frame[FEES].gt(0).to_numpy()
    mixed = frame.CryoSleep.eq(False).to_numpy() & p[:, [1, 2]].any(1) & p[:, [0, 3, 4]].any(1)
    asleep = frame.CryoSleep.eq(True).to_numpy() & ~p.any(1)
    masks = dict(known=known, later=later, common=known & common[:n], persistent=known & persistent[:n],
                 uncovered=known & persistent[:n] & uncovered[:n])
    masks['uncovered_awake_mixed'] = masks['uncovered'] & mixed[:n]
    masks['uncovered_sleep'] = masks['uncovered'] & asleep[:n]
    assert (masks['uncovered'] & wrong).sum() == 482

    def measure(flag):
        return {name: count(flag[:n], scope, wrong) for name, scope in masks.items()} | {'test': int(flag[n:].sum())}

    results, all_actions = {}, []
    modes = MODES + ('tree_stack', 'stack_and_true', 'stack_and_rewired')
    for tag, fold in zip(TAGS, folds, strict=True):
        with np.load(OUT/f'{tag}.npz') as z, np.load(CLEAN/f'{tag}.npz') as stack:
            np.testing.assert_array_equal(z['ids'], ids)
            np.testing.assert_array_equal(z['y'], y)
            np.testing.assert_array_equal(z['fold'], fold)
            np.testing.assert_array_equal(z['fold'], stack['fold'])
            p, matching = z['p'], json.loads(str(z['matching']))
            c = stack['probability'][:, 1]
        p = np.column_stack((p, c, .65*c + .35*p[:, 3], .65*c + .35*p[:, 2]))
        changes = (p >= .5) != parent[:, None]
        rules = dict(zip(modes, changes.T, strict=True))
        rules['match_only'] = changes[:, 3] & ~changes[:, :3].any(1)
        rules['blend_only'] = changes[:, 5] & ~changes[:, 4] & ~changes[:, 6]
        all_actions.append(rules)
        valid = (p[:n] >= .5) == y[:, None]
        results[tag] = dict(correct={name: dict(zip(modes, valid[rows].sum(0).tolist(), strict=True))
                                     for name, rows in masks.items()},
                            matching=matching, actions={name: measure(v) for name, v in rules.items()})
        np.savez_compressed(OUT/f'{tag}_aligned.npz', ids=ids, y=y, parent=parent, probabilities=p, **rules)
        print(tag, results[tag]['correct']['known'], results[tag]['actions']['match_only']['uncovered'], flush=True)
    repeated = {name: np.count_nonzero([r[name] for r in all_actions], axis=0) >= 2 for name in all_actions[0]}
    np.savez_compressed(OUT/'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    totals = {name: measure(flag) for name, flag in repeated.items()}
    REPORT.write_text(json.dumps(dict(reference=59199611,
        scope_errors={name: int((rows & wrong).sum()) for name, rows in masks.items()}, splits=results, repeated=totals,
        method='Build one-to-one opposite-label pairs from separate bookings using minimum assignment distance. Match '
               'origin, destination, sleep, VIP, deck, side, solo status, positive and missing fee masks, and age '
               'observation state exactly. Controls are ordinary probability training, ranking on the same pairs, and '
               'paths rewired within each same-profile group using identical endpoint counts. Interpolate continuous '
               'model features and give the resulting path points corresponding fractional training targets. These are '
               'regularization targets. The control and real path training preserve the exact categorical values. '
               'All routes exclude reserved and queried groups. Score repairs only afterward against the official '
               'incumbent, using a fixed blend with the isolated tree stack as a further comparator.'), indent=2) + '\n')
    print('repeated', {key: (v['known'], v['later'], v['uncovered'], v['test']) for key, v in totals.items()}, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['worker']:
        worker()
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            run()
