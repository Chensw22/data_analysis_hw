"""Separate fixed-budget receipt composition effects by averaging every valid reallocation."""
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dec02_exact_receipt_permutations'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/isolate_receipt_assignment_by_exact_permutations_d02.json'
TAGS = ('reserved-raw-80971', 'booking_contiguous', 'berth_contiguous')
MODES = ('invariant', 'unstructured', 'between_families', 'within_families', 'matched_sham', 'exact_decomposition')
RETAIL = (1, 2)
PERSONAL = (0, 3, 4)


def allocations(values):
    paid = values > 0
    amount = np.where(paid, values, 0.)
    width = values.shape[1]
    pattern = paid @ (1 << np.arange(width))
    pieces = {}
    sizes = np.empty(len(values), dtype=int)
    for key in np.unique(pattern):
        rows = np.flatnonzero(pattern == key)
        places = np.flatnonzero(paid[rows[0]])
        perm = np.asarray(list(itertools.permutations(places)), dtype=int)
        lookup = np.tile(np.arange(width), (len(perm), 1))
        lookup[:, places] = perm
        donor = amount[rows[:, None, None], lookup[None]]
        np.testing.assert_array_equal(donor[:, 0], amount[rows])
        np.testing.assert_array_equal(donor > 0, np.broadcast_to(paid[rows, None, :], donor.shape))
        np.testing.assert_array_equal(donor.sum(2), np.broadcast_to(amount[rows].sum(1)[:, None], donor.shape[:2]))
        # A within-family orbit consists of all assignments with the same source positions in retail.
        signature = np.sum((1 << lookup[:, RETAIL]) * paid[rows[0], list(RETAIL)], axis=1)
        shares = donor / np.maximum(1., donor.sum(2, keepdims=True))
        features = np.concatenate((np.log1p(donor) / 6, shares), axis=2)
        pieces[key] = rows, features, signature
        sizes[rows] = len(perm)
    offsets = np.r_[0, sizes.cumsum()]
    flat = np.empty((offsets[-1], 2 * width), np.float32)
    membership = np.empty(offsets[-1], dtype=int)
    for rows, values, cells in pieces.values():
        target = offsets[rows, None] + np.arange(len(cells))
        flat[target] = values
        membership[target] = cells
    return flat, membership, offsets, sizes


def pack_positions(rows, offsets, sizes):
    spans = sizes[rows]
    owners = np.repeat(np.arange(len(rows)), spans)
    start = np.r_[0, spans.cumsum()[:-1]]
    real = offsets[rows]
    selected = real[owners] + np.arange(spans.sum()) - start[owners]
    return owners, start, selected


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(OUT / 'design.npz') as packet:
        ids, y, group, reserved, folds, invariant, flat, cell, offsets, sizes = [packet[key] for key in
            ('ids', 'y', 'group', 'reserved', 'folds', 'invariant', 'flat', 'cell', 'offsets', 'sizes')]
    labels = torch.tensor(y, dtype=torch.float32)
    assignments = torch.as_tensor(flat)
    n = len(y)

    class Forecaster(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = nn.Sequential(nn.Linear(invariant.shape[1], 42), nn.LayerNorm(42), nn.SiLU(),
                                      nn.Linear(42, 24), nn.SiLU())
            self.aggregate = nn.Linear(24, 1)
            self.detail = nn.Sequential(nn.Linear(24 + flat.shape[1], 20), nn.SiLU(), nn.Linear(20, 1))

        def forward(self, profile, rows, mode, sham):
            h = self.base(profile[rows])
            prior = self.aggregate(h).flatten()
            if mode == 0:
                return prior
            if mode == 1:
                interaction = self.detail(torch.cat((h, assignments[offsets[rows]]), dim=1)).flatten()
                return prior + interaction
            owner, starts, selected = pack_positions(rows, offsets, sizes)
            chosen = sham[rows] if mode == 4 else np.zeros(len(rows), dtype=int)
            actual = starts + chosen
            code = cell[selected[actual]]
            inner = torch.tensor(cell[selected] == code[owner], dtype=torch.float32)
            z = self.detail(torch.cat((h[owner], assignments[selected]), dim=1)).flatten()
            average = torch.zeros_like(prior).index_add_(0, torch.as_tensor(owner), z) / torch.as_tensor(sizes[rows])
            family_total = torch.zeros_like(prior).index_add_(0, torch.as_tensor(owner), z * inner)
            family_size = torch.zeros_like(prior).index_add_(0, torch.as_tensor(owner), inner)
            within = family_total / family_size
            across = within - average
            identity = z[actual] - within
            if mode == 2:
                return prior + across
            if mode == 3:
                return prior + identity
            return prior + across + identity

    for j, (tag, fold) in enumerate(zip(TAGS, folds, strict=True)):
        result = np.full((len(ids), len(MODES)), np.nan)
        for k in range(5):
            train = np.flatnonzero(~reserved[:n] & (fold[:n] != k))
            query = np.flatnonzero(fold == k)
            assert not reserved[train].any() and not np.isin(group[train], group[query]).any()
            profile = torch.tensor(((invariant - invariant[train].mean(0)) / invariant[train].std(0).clip(.15)).clip(-6, 6),
                                   dtype=torch.float32)
            seed = 92137 + 19 * j + k
            sham = np.random.default_rng(seed + 75).integers(sizes)
            for mode in range(len(MODES)):
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                model = Forecaster()
                opt = torch.optim.AdamW(model.parameters(), lr=.0017, weight_decay=.032)
                predictions = []
                for epoch in range(24):
                    for rows in np.array_split(rng.permutation(train), int(np.ceil(len(train) / 240))):
                        z = model(profile, rows, mode, sham)
                        loss = F.binary_cross_entropy_with_logits(z, labels[rows])
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    if epoch in (14, 19, 23):
                        with torch.no_grad():
                            predictions.append(torch.cat([model(profile, q, mode, sham).sigmoid() for q in
                                                          np.array_split(query, int(np.ceil(len(query) / 400)))]).numpy())
                result[query, mode] = np.mean(predictions, axis=0)
        assert np.isfinite(result).all()
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, probabilities=result, fold=fold)
        print('fit', tag, flush=True)


def run():
    import pandas as pd

    from age_hazard_evidence_n29 import FEES, count
    from paired_view_interactions_n28 import matrices
    from rebuild_reserved_order_models_d02 import OUT as CLEAN
    from route_archived_corrections_on_later_bookings_d02 import OUT as HISTORY
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    with np.load(CLEAN / 'design.npz') as packet:
        np.testing.assert_array_equal(packet['ids'], ids)
        np.testing.assert_array_equal(packet['y'], y)
        reserved, group, folds = (packet[k] for k in ('reserved', 'group', 'folds'))
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{part}.csv', usecols=lambda col: col != 'Name')
                       for part in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    np.testing.assert_array_equal(frame.Transported.iloc[:n], y)
    assert reserved[np.flatnonzero(later)].all() and reserved[n:].all()
    values = frame[FEES].to_numpy(float)
    positive = values > 0
    amount = np.where(positive, values, 0.)
    reg, _, location, party = matrices(frame.drop(columns='Transported'))
    invariant = np.c_[reg, location, party, np.log1p(amount.sum(1))/6, np.log1p(np.sort(amount, axis=1))/6,
                      positive, np.isnan(values)]
    flat, cell, offsets, sizes = allocations(values)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'design.npz', ids=ids, y=y, group=group, reserved=reserved, folds=folds, invariant=invariant,
                        flat=flat, cell=cell, offsets=offsets, sizes=sizes)
    subprocess.run([str(ROOT / '.venv-neural/bin/python'), __file__, 'worker'], check=True)

    with np.load(HISTORY / 'actions.npz') as archive:
        for key, value in [('ids', ids), ('y', y), ('parent', parent)]:
            np.testing.assert_array_equal(archive[key], value)
        uncovered = ~archive['full'].any(1)
    wrong = y != parent[:n]
    deck = frame.Cabin.str.split('/', expand=True)[0].to_numpy(str)
    mixed = frame.CryoSleep.eq(False).to_numpy() & positive[:, RETAIL].any(1) & positive[:, PERSONAL].any(1)
    no_charge_sleep = frame.CryoSleep.eq(True).to_numpy() & ~positive.any(1)
    scopes = dict(all=known, later=later, common=known & common[:n], persistent=known & persistent[:n],
                  uncovered=known & persistent[:n] & uncovered[:n], mixed=known & mixed[:n],
                  f_mixed_uncovered=known & persistent[:n] & uncovered[:n] & (deck[:n] == 'F') & mixed[:n] & ~parent[:n],
                  g_sleep_uncovered=known & persistent[:n] & uncovered[:n] & (deck[:n] == 'G') & no_charge_sleep[:n] & parent[:n])
    assert (scopes['uncovered'] & wrong).sum() == 482

    def measure(actions):
        return {name: count(actions[:n], mask, wrong) for name, mask in scopes.items()} | {'test': int(actions[n:].sum())}

    results, comparisons = {}, []
    modes = MODES + ('clean_tree_stack', 'stack_plus_exact', 'stack_plus_sham')
    for tag, fold in zip(TAGS, folds, strict=True):
        with np.load(OUT / f'{tag}.npz') as outcome, np.load(CLEAN / f'{tag}.npz') as prior:
            np.testing.assert_array_equal(outcome['ids'], ids)
            np.testing.assert_array_equal(outcome['y'], y)
            np.testing.assert_array_equal(outcome['fold'], prior['fold'])
            np.testing.assert_array_equal(outcome['fold'], fold)
            score = outcome['probabilities']
            anchor = prior['probability'][:, 1]
        everything = np.column_stack((score, anchor, .65 * anchor + .35 * score[:, -1], .65 * anchor + .35 * score[:, -2]))
        decisions = (everything >= .5) != parent[:, None]
        options = dict(zip(modes, decisions.T, strict=True))
        options['exact_only'] = decisions[:, 5] & ~decisions[:, :5].any(1)
        options['blend_only'] = decisions[:, 7] & ~decisions[:, 6] & ~decisions[:, 8]
        comparisons.append(options)
        correct = (everything[:n] >= .5) == y[:, None]
        results[tag] = dict(correct={name: dict(zip(modes, correct[mask].sum(0).tolist(), strict=True))
                                     for name, mask in scopes.items()}, actions={name: measure(flag) for name, flag in options.items()})
        np.savez_compressed(OUT / f'{tag}_aligned.npz', ids=ids, y=y, parent=parent, probabilities=everything, **options)
        print(tag, results[tag]['correct']['all'], results[tag]['actions']['exact_only']['uncovered'], flush=True)
    repeated = {name: np.count_nonzero([choices[name] for choices in comparisons], axis=0) >= 2 for name in comparisons[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    report = dict(reference=59199611, permutations=int(sizes.sum()), people=len(ids),
                  scope_errors={name: int((mask & wrong).sum()) for name, mask in scopes.items()},
                  splits=results, repeated={name: measure(flag) for name, flag in repeated.items()},
                  method='Compare directly observed amount assignment against its whole permutation orbit among observed '
                         'positive services. Define between-family evidence by the difference between the average neural '
                         'score on the orbit preserving the original allocation to retail and the overall orbit average. '
                         'Within-family evidence is the exact observed score relative to its restricted orbit. All orbits '
                         'hold total charges, individual amounts as an unordered set, availability, positive states, and '
                         'the observed missingness pattern constant. A matched sham replaces the observed assignment with '
                         'one uniformly drawn from exactly the same orbit. Train against binary outcomes without any '
                         'prediction from the incumbent. Whole reserved and query bookings are excluded from supervised '
                         'fits, including the fixed probability blend. The historically selected incumbent and hard cohort '
                         'are only used to measure changes.')
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    print('repeated', {name: (q['all'], q['later'], q['uncovered'], q['test']) for name, q in report['repeated'].items()}, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['worker']:
        worker()
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            run()
