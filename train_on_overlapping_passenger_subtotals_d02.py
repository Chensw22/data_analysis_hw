"""Train whole-roster models with overlapping, booking-weighted outcome subtotals."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dec02_overlapping_passenger_subtotals'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/train_on_overlapping_passenger_subtotals_d02.json'
TAGS = ('subtotals-14551', 'subtotals-55987', 'contiguous')
ARMS = ('individual', 'shuffled_subtotals', 'actual_subtotals', 'shuffled_alone', 'subtotals_alone')


def partitions(views):
    from sklearn.cluster import MiniBatchKMeans

    scaled = [(v - v.mean(0)) / v.std(0).clip(.30) / np.sqrt(v.shape[1]) for v in views]
    layouts = (*scaled, np.column_stack(scaled))
    bands = []
    offset = 0
    for index, layout in enumerate(layouts):
        for size in (20, 64):
            estimator = MiniBatchKMeans(n_clusters=size, n_init=3, batch_size=768, random_state=1739 + index)
            codes = estimator.fit_predict(layout)
            bands.append(codes + offset)
            offset += size
    return np.column_stack(bands), offset


def substitute_partitions(codes, group, profile):
    rng = np.random.default_rng(62213)
    shuffled = np.arange(len(group))
    for cell in np.unique(profile):
        pool = rng.permutation(np.flatnonzero(profile == cell))
        pool = pool[np.argsort(group[pool], kind='stable')]
        step = int(np.unique(group[pool], return_counts=True)[1].max())
        if 2 * step <= len(pool):
            shuffled[pool] = np.roll(pool, step)
    assert not ((group == group[shuffled]) & (shuffled != np.arange(len(group)))).any()
    np.testing.assert_array_equal(profile, profile[shuffled])
    np.testing.assert_array_equal(np.sort(shuffled), np.arange(len(group)))
    return codes[shuffled], int(np.count_nonzero(shuffled != np.arange(len(group))))


def membership(codes, group, bins, observed):
    """Normalize to equal booking weight within every bag, using early fit rows only."""
    row = np.repeat(np.arange(len(group)), codes.shape[1])
    bag = codes.ravel()
    pair = bag * (group.max() + 1) + group[row]
    _, inverse, counts = np.unique(pair, return_inverse=True, return_counts=True)
    counts_per_bag = np.bincount(bag, weights=1. / counts[inverse], minlength=bins)
    enough = counts_per_bag >= 12 - 1.e-8
    weight = 1. / counts[inverse] / counts_per_bag[bag]
    retain = enough[bag]
    row, bag, weight = row[retain], bag[retain], weight[retain]
    target = np.bincount(bag, weights=observed[row] * weight, minlength=bins)
    np.testing.assert_allclose(np.bincount(bag, weights=weight, minlength=bins)[enough], 1.)
    np.testing.assert_allclose(counts_per_bag, counts_per_bag.round(), atol=1.e-7)
    weights_by_bag = np.where(enough, np.sqrt(counts_per_bag), 0.)
    weights_by_bag /= weights_by_bag.sum()
    return (row, bag, weight), target, weights_by_bag, int(enough.sum())


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(OUT / 'design.npz') as z:
        ids, features, codes, shuffled, bins, group, prior, y, early, folds = [z[k] for k in
            ('ids', 'features', 'codes', 'shuffled', 'bins', 'group', 'prior', 'y', 'early', 'folds')]
    seeds = (55471, 72523, 14719)
    n = len(y)
    baselines = torch.tensor(prior, dtype=torch.float32)
    labels = torch.tensor(y, dtype=torch.float32)
    tables = []
    for tag, fold, seed in zip(TAGS, folds, seeds, strict=True):
        results = np.full((len(ids), len(ARMS)), np.nan)
        details = []
        for k in range(5):
            train = np.flatnonzero(early & (fold != k))
            query = np.flatnonzero(fold == k) if k < 4 else np.arange(n, len(ids))
            assert not np.isin(group[train], group[query]).any()
            scale = features[train].std(0).clip(.15)
            x = torch.tensor(((features-features[train].mean(0))/scale).clip(-6, 6), dtype=torch.float32)
            local, requested = x[train], x[query]
            aggregates = []
            for partitions_by_row in (shuffled, codes):
                (row, bag, weight), target, reliability, retained = membership(partitions_by_row[train], group[train],
                                                                                int(bins), y[train])
                aggregates.append((torch.tensor(row), torch.tensor(bag), torch.tensor(weight, dtype=torch.float32),
                                   torch.tensor(target, dtype=torch.float32), torch.tensor(reliability, dtype=torch.float32),
                                   retained))
            details.append(dict(train=len(train), query=len(query), shuffled_bags=aggregates[0][-1],
                                actual_bags=aggregates[1][-1]))
            for mode, arm in enumerate(ARMS):
                torch.manual_seed(seed + k)
                model = nn.Sequential(nn.Linear(features.shape[1], 40), nn.LayerNorm(40), nn.SiLU(),
                                      nn.Linear(40, 28), nn.SiLU(), nn.Linear(28, 1))
                nn.init.zeros_(model[-1].weight)
                nn.init.zeros_(model[-1].bias)
                optimizer = torch.optim.AdamW(model.parameters(), lr=.007, weight_decay=.025)
                row, bag, weight, target, reliability, _ = aggregates[not arm.startswith('shuffled')]
                snapshots = []
                for epoch in range(185):
                    residual = model(local).flatten()
                    logits = baselines[train] + residual
                    loss = .022 * residual.square().mean()
                    if not arm.endswith('_alone'):
                        loss = loss + F.binary_cross_entropy_with_logits(logits, labels[train])
                    if mode:
                        predicted = torch.zeros_like(target).index_add_(0, bag, weight * logits.sigmoid()[row])
                        subtotal = F.binary_cross_entropy(predicted.clamp(.00001, .99999), target, reduction='none')
                        loss = loss + 1.5 * (reliability * subtotal).sum()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    if epoch in (99, 139, 184):
                        with torch.no_grad():
                            snapshots.append((baselines[query] + model(requested).flatten()).numpy())
                results[query, mode] = np.mean(snapshots, axis=0)
        assert np.isfinite(results).all()
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, logits=results)
        tables.append(details)
        print('fitted', tag, flush=True)
    (OUT / 'fits.json').write_text(json.dumps(tables))


def run():
    import pandas as pd

    from age_hazard_evidence_n29 import ART, FEES, count
    from blind_neural_kernel_benchmark_d01 import allocation
    from paired_view_interactions_n28 import matrices
    from route_archived_corrections_on_later_bookings_d02 import OUT as BANK
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{part}.csv', usecols=lambda field: field != 'Name')
                       for part in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(y, frame.Transported.iloc[:n])
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    early = known & ~np.isin(group[:n], group[:n][later])
    reg, bill, berth, party = matrices(frame)
    codes, bins = partitions((reg, bill, np.column_stack((berth, party))))
    observed = frame[FEES].gt(0).to_numpy()
    shopping = observed[:, [1, 2]].any(1)
    personal = observed[:, [0, 3, 4]].any(1)
    sleep_state = pd.factorize(frame.CryoSleep, use_na_sentinel=False)[0]
    solo = np.bincount(group)[group] == 1
    profile = sleep_state * 8 + 4 * shopping + 2 * personal + solo
    shuffled, affected = substitute_partitions(codes, group, profile)
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as z:
        np.testing.assert_array_equal(z['ids'], ids)
        prior = np.where(parent, 1., -1.) * z['conf'].clip(.0001, 7)
    features = np.column_stack((reg, bill, berth, party, prior / 4))
    folds = [group[:n] * 4 // (group.max() + 1) if tag == 'contiguous' else allocation(group[:n], tag, 4)
             for tag in TAGS]
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'design.npz', ids=ids, y=y, group=group, features=features, prior=prior, bins=bins,
                        codes=codes, shuffled=shuffled, folds=np.stack(folds), early=early)
    print(len(ids), 'passengers clustered using', codes.shape[1], 'partitions; placebo moved', affected, flush=True)
    subprocess.run([str(ROOT / '.venv-neural/bin/python'), __file__, 'worker'], check=True)

    with np.load(BANK / 'actions.npz') as previous:
        for field, value in (('ids', ids), ('y', y), ('parent', parent)):
            np.testing.assert_array_equal(previous[field], value)
        untouched = ~previous['full'].any(1)
    wrong = y != parent[:n]
    awake = frame.CryoSleep.eq(False).to_numpy()
    sleep = frame.CryoSleep.eq(True).to_numpy()
    mixed = solo & awake & shopping & personal
    zero = solo & sleep & ~(shopping | personal)
    local = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=later,
                 uncovered_persistent=known & persistent[:n] & untouched[:n],
                 later_uncovered_persistent=later & persistent[:n] & untouched[:n],
                 solo_mixed=known & mixed[:n], solo_sleep_no_positive=known & zero[:n])
    assert (wrong & local['uncovered_persistent']).sum() == 482

    def measure(mask):
        return {key: count(mask[:n], scope, wrong) for key, scope in local.items()} | {'test': int(mask[n:].sum())}

    results, choices = {}, []
    fitting = json.loads((OUT / 'fits.json').read_text())
    for tag, counts in zip(TAGS, fitting, strict=True):
        with np.load(OUT / f'{tag}.npz') as z:
            np.testing.assert_array_equal(z['ids'], ids)
            np.testing.assert_array_equal(z['y'], y)
            logits = z['logits']
        own, placebo, actual, placebo_alone, only = ((logits >= 0) != parent[:, None]).T
        actions = dict(zip(ARMS, (own, placebo, actual, placebo_alone, only), strict=True),
                       actual_only=actual & ~own & ~placebo, subtotal_alone_only=only & ~own & ~placebo_alone,
                       both_actual=actual & only & ~own & ~placebo & ~placebo_alone)
        choices.append(actions)
        masked, target = logits[:n][known], y[known, None]
        results[tag] = dict(correct=dict(zip(ARMS, ((masked >= 0) == target).sum(0).tolist())),
                            log_loss=dict(zip(ARMS, (np.logaddexp(0, masked) - target * masked).mean(0).tolist())),
                            moves={key: measure(value) for key, value in actions.items()}, training=counts)
        print(tag, results[tag]['correct'], measure(actions['actual_only'])['uncovered_persistent'], flush=True)
    repeated = {key: np.count_nonzero([a[key] for a in choices], axis=0) >= 2 for key in choices[0]}
    measured = {key: measure(flag) for key, flag in repeated.items()}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611, eligible_bag_count=bins, placebo_moved=affected, splits=results,
        repeated=measured, cohorts={key: int((mask & wrong).sum()) for key, mask in local.items()},
        method='Construct feature-only clusterings for registration, receipts, berth with booking and their combination. '
               'Use two resolutions per view. Each observed training booking contributes equal mass to the subtotals for '
               'its cluster, with at least 12 training bookings per included cluster. The model predicts each passenger '
               'and is penalized if the arithmetic average within each overlapping bag differs from the measured outcome '
               'rate. Individual-only, paired individual and bag, and bag-only arms share a model shape and initialization. '
               'Both subtotal treatments also use a separate matched shuffled control. Shuffling retains donor sleep, '
               'whether retail and personal services have positive '
               'charges, and solo status. Bag totals contain only the early training labels for the current fold. The '
               'historically chosen scored reference and archived unseen cohort are held fixed for this comparison.'), indent=2) + '\n')
    print('repeated', measured, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['worker']:
        worker()
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            run()
