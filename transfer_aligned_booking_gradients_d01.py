"""Protect the solo outcome gradient when transferring labels from larger bookings."""
import json
import subprocess
import sys

import numpy as np

from transfer_companion_targets_to_solo_d01 import OUT as MANIFEST, ROOT

OUT = ROOT / 'artifacts/dec01_transfer_aligned_booking_gradients'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/transfer_aligned_booking_gradients_d01.json'
TAGS = ('aligned-transfer-63977', 'aligned-transfer-27073', 'contiguous')
MODES = ('solo_only', 'always_transfer', 'project_conflict', 'discard_conflict')


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(OUT / 'design.npz') as packet:
        ids, y, x, group, solo, prior, folds, early, reserved = [packet[k] for k in
            ('ids', 'y', 'x', 'group', 'solo', 'prior', 'folds', 'early', 'reserved')]

    def fit(features, target, source, query, seed, mode):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = nn.Sequential(nn.Linear(features.shape[1], 56), nn.LayerNorm(56), nn.SiLU(),
                              nn.Linear(56, 24), nn.LayerNorm(24), nn.SiLU(), nn.Linear(24, 1))
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
        params = tuple(model.parameters())
        optimizer = torch.optim.AdamW(params, lr=.0016, weight_decay=.02)
        response = torch.tensor(y, dtype=torch.float32)
        offset = torch.tensor(prior, dtype=torch.float32)

        def gradient(indices):
            delta = model(features[indices]).flatten()
            loss = F.binary_cross_entropy_with_logits(offset[indices] + delta, response[indices])
            return torch.autograd.grad(loss + .02 * delta.square().mean(), params)

        p, conflicts, steps = [], 0, 0
        for epoch in range(24):
            source_order = rng.permutation(source)
            batches = np.array_split(rng.permutation(target), int(np.ceil(len(target) / 160)))
            source_batches = np.array_split(source_order, len(batches))
            for target_batch, source_batch in zip(batches, source_batches, strict=True):
                gt = gradient(target_batch)
                gs = gradient(source_batch)
                norm = sum((g * g).sum() for g in gt)
                dot = sum((a * b).sum() for a, b in zip(gt, gs, strict=True))
                conflict = int(dot.item() < 0)
                steps += 1
                conflicts += conflict
                coefficient = (dot / norm.clamp_min(1.e-8)).clamp(max=0) if mode == 2 else 0.
                transfer = 0. if mode == 0 or (mode == 3 and conflict) else .65
                optimizer.zero_grad()
                for param, main, auxiliary in zip(params, gt, gs, strict=True):
                    param.grad = main + transfer * (auxiliary - coefficient * main)
                optimizer.step()
            if epoch in (13, 18, 23):
                with torch.no_grad():
                    p.append((offset[query] + model(features[query]).flatten()).numpy())
        return np.mean(p, axis=0), conflicts / steps

    for variant, (tag, fold) in enumerate(zip(TAGS, folds, strict=True)):
        score = np.full((len(ids), len(MODES)), np.nan)
        conflict_rates = []
        for k in range(5):
            train = np.flatnonzero(early & (fold[:len(y)] != k))
            query = np.flatnonzero(solo & ((reserved | (np.arange(len(ids)) >= len(y))) if k == 4
                                          else (~reserved & (np.arange(len(ids)) < len(y)) & (fold == k))))
            assert not np.isin(group[train], group[query]).any()
            assert not reserved[train].any()
            scaled = ((x - x[train].mean(0)) / x[train].std(0).clip(.13)).clip(-6, 6)
            features = torch.tensor(np.column_stack((scaled, solo, prior / 4)), dtype=torch.float32)
            rate = []
            for j in range(len(MODES)):
                score[query, j], fraction = fit(features, train[solo[train]], train[~solo[train]], query,
                                                84889 + 17 * variant + k, j)
                rate.append(fraction)
            conflict_rates.append(rate)
        np.testing.assert_array_equal(np.isfinite(score).all(1), solo)
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, score=score, rates=conflict_rates)
        print(tag, 'completed', flush=True)


def run():
    from age_hazard_evidence_n29 import count
    from blind_neural_kernel_benchmark_d01 import allocation
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    with np.load(MANIFEST / 'design.npz') as packet:
        np.testing.assert_array_equal(packet['ids'], ids)
        np.testing.assert_array_equal(packet['y'], y)
        data = {k: packet[k] for k in ('ids', 'y', 'x', 'group', 'solo', 'prior', 'early', 'reserved')}
    solo, group = data['solo'], data['group']
    assert np.array_equal(data['reserved'], np.isin(group, group[:n][later]))
    folds = [group * 4 // (group.max() + 1) if tag == 'contiguous' else allocation(group, tag, 4) for tag in TAGS]
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'design.npz', **data, folds=np.stack(folds))
    subprocess.run([str(ROOT / '.venv-neural/bin/python'), __file__, 'worker'], check=True)
    scope = dict(all_solo=known & solo[:n], common_solo=known & common[:n] & solo[:n],
                 persistent_solo=known & persistent[:n] & solo[:n], later_solo=later & solo[:n])
    wrong = y != parent[:n]

    def measure(flag):
        return {name: count(flag[:n], mask, wrong) for name, mask in scope.items()} | {'test': int(flag[n:].sum())}

    records, actions = {}, []
    for tag in TAGS:
        with np.load(OUT / f'{tag}.npz') as archive:
            np.testing.assert_array_equal(archive['ids'], ids)
            np.testing.assert_array_equal(archive['y'], y)
            p, rates = archive['score'], archive['rates']
        solo_only, pooled, projected, discard = (solo[:, None] & ((p >= 0) != parent[:, None])).T
        flags = dict(solo_only=solo_only, pooled=pooled, projected=projected, discard=discard,
                     added_projection=projected & ~pooled & ~solo_only,
                     aligned_consensus=projected & discard & ~pooled & ~solo_only)
        compare = scope['all_solo']
        records[tag] = dict(correct=dict(zip(MODES, ((p[:n][compare] >= 0) == y[compare, None]).sum(0).tolist())),
                            actions={k: measure(v) for k, v in flags.items()}, gradient_conflicts=rates.tolist())
        actions.append(flags)
        print(tag, records[tag]['correct'], records[tag]['actions']['added_projection'], flush=True)
    repeated = {name: np.count_nonzero([v[name] for v in actions], axis=0) >= 2 for name in actions[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611, splits=records, repeated={k: measure(v) for k, v in repeated.items()},
        method='Shared anchored neural model, identically seeded and batched by domain. Use solo passenger '
               'outcome gradients alone, add the full multiple-booking gradient, remove the component that '
               'opposes the solo gradient, or discard the entire conflicting update. Each batch uses only '
        'labels from its own domain and outer training set. Every later booking is reserved. Test and later '
        'repetitions reuse the early training orders but vary the initialization and batch order. '
               'This tests transfer of outcome evidence rather than reconstruction of companion fields.'), indent=2) + '\n')
    print({name: measure(flag) for name, flag in repeated.items()}, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['worker']:
        worker()
    else:
        run()
