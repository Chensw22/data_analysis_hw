"""Test whether registration and berth context should change how amounts are encoded."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dec02_condition_receipt_encoder_on_manifest'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/condition_receipt_encoder_on_manifest_d02.json'
TAGS = ('context-encoder-59393', 'context-encoder-66047', 'contiguous')
MODES = ('direct_mlp', 'additive_towers', 'matched_shuffled_context', 'contextual_encoder')


def matched_contexts(groups, cells, train, query, seed):
    rng = np.random.default_rng(seed)
    donors = np.arange(len(groups))
    for c in np.unique(cells[train]):
        pool = train[cells[train] == c]
        ranked = pool[np.lexsort((rng.random(len(pool)), groups[pool]))]
        largest = np.unique(groups[ranked], return_counts=True)[1].max()
        if len(ranked) >= 2 * largest:
            donors[ranked] = np.roll(ranked, largest)
    for c in np.unique(cells[query]):
        q = query[cells[query] == c]
        pool = train[cells[train] == c]
        if len(pool):
            donors[q] = rng.choice(pool, len(q), replace=True)
    changed = donors != np.arange(len(groups))
    assert not np.any(groups[donors[changed]] == groups[changed])
    np.testing.assert_array_equal(cells, cells[donors])
    return donors


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(OUT / 'design.npz') as z:
        ids, y, meta, charges, groups, cells, prior, folds, early = [z[k] for k in
            ('ids', 'y', 'meta', 'charges', 'groups', 'cells', 'prior', 'folds', 'early')]
    truth = torch.tensor(y, dtype=torch.float32)
    anchor = torch.tensor(prior, dtype=torch.float32)
    n = len(y)

    class Network(nn.Module):
        def __init__(self, mode):
            super().__init__()
            self.mode = mode
            self.context = nn.Sequential(nn.Linear(meta.shape[1], 48), nn.LayerNorm(48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU())
            self.receipt = nn.Linear(charges.shape[1], 32)
            self.mix = nn.Linear(32, 24)
            self.scale_first = nn.Linear(24, 64)
            self.scale_second = nn.Linear(24, 48)
            self.own = nn.Linear(24, 1)
            self.amount = nn.Linear(24, 1)
            self.direct = nn.Sequential(nn.Linear(meta.shape[1] + charges.shape[1], 64), nn.LayerNorm(64), nn.SiLU(),
                                        nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))
            for head in (self.own, self.amount, self.direct[-1]):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
            for modulation in (self.scale_first, self.scale_second):
                nn.init.normal_(modulation.weight, std=.025)
                nn.init.zeros_(modulation.bias)

        def forward(self, context, bill, match):
            if self.mode == 0:
                return self.direct(torch.column_stack((context, bill))).flatten()
            personal = self.context(context)
            h = self.receipt(bill)
            if self.mode >= 2:
                conditioning = self.context(match) if self.mode == 2 else personal
                shift, scale = self.scale_first(conditioning).chunk(2, 1)
                h = (1 + .5 * scale.tanh()) * h + .5 * shift.tanh()
            h = self.mix(F.silu(h))
            if self.mode >= 2:
                shift, scale = self.scale_second(conditioning).chunk(2, 1)
                h = (1 + .5 * scale.tanh()) * h + .5 * shift.tanh()
            return (self.own(personal) + self.amount(F.silu(h))).flatten()

    for i, (tag, fold) in enumerate(zip(TAGS, folds, strict=True)):
        scores = np.full((len(ids), len(MODES)), np.nan)
        support = []
        for k in range(5):
            train = np.flatnonzero(early & (fold != k))
            query = np.flatnonzero(fold == k) if k < 4 else np.arange(n, len(ids))
            assert not np.isin(groups[train], groups[query]).any()
            seed = 25331 + 19 * i + k
            placebo = matched_contexts(groups, cells, train, query, seed)
            support.append([int((placebo[train] != train).sum()), int((placebo[query] != query).sum())])

            def standardized(v):
                return torch.tensor(((v - v[train].mean(0)) / v[train].std(0).clip(.15)).clip(-6, 6), dtype=torch.float32)

            personal, bill = standardized(meta), standardized(charges)
            for mode in range(len(MODES)):
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                model = Network(mode)
                optimizer = torch.optim.AdamW(model.parameters(), lr=.0017, weight_decay=.025)
                match = personal[placebo] if mode == 2 else personal
                snapshots = []
                for epoch in range(26):
                    for rows in np.array_split(rng.permutation(train), int(np.ceil(len(train) / 224))):
                        move = model(personal[rows], bill[rows], match[rows])
                        likelihood = F.binary_cross_entropy_with_logits(anchor[rows] + move, truth[rows])
                        optimizer.zero_grad()
                        (likelihood + .024 * move.square().mean()).backward()
                        optimizer.step()
                    if epoch in (14, 20, 25):
                        with torch.no_grad():
                            snapshots.append((anchor[query] + model(personal[query], bill[query], match[query])).numpy())
                scores[query, mode] = np.mean(snapshots, axis=0)
        assert np.isfinite(scores).all()
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, scores=scores, support=support)
        print(tag, flush=True)


def run():
    import pandas as pd

    from age_hazard_evidence_n29 import ART, FEES, count
    from blind_neural_kernel_benchmark_d01 import allocation
    from paired_view_interactions_n28 import matrices
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{s}.csv', usecols=lambda c: c != 'Name')
                       for s in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    np.testing.assert_array_equal(frame.Transported.iloc[:n], y)
    groups = frame.PassengerId.str[:4].astype(int).to_numpy()
    early = known & ~np.isin(groups[:n], groups[:n][later])
    solo = ~frame.PassengerId.str[:4].duplicated(keep=False).to_numpy()
    charges = frame[FEES].fillna(0).to_numpy()
    pos = charges > 0
    retail, services = pos[:, [1, 2]].any(1), pos[:, [0, 3, 4]].any(1)
    awake = frame.CryoSleep.eq(False).to_numpy()
    sleep = frame.CryoSleep.eq(True).to_numpy()
    reg, bills, berth, party = matrices(frame)
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as p:
        np.testing.assert_array_equal(p['ids'], ids)
        conf = p['conf'].clip(.0001, 7)
    prior = np.where(parent, conf, -conf)
    # Recipient and placebo context share purchase regime, sleeping status and confidence band.
    state = retail.astype(int) + 2 * services + 4 * sleep + 8 * solo
    margin_band = np.digitize(conf, [.3, .7, 1.5, 2.8])
    cells = 10 * state + 5 * parent + margin_band
    fields = np.column_stack((reg, berth, party, prior / 4))
    log_amount = np.log1p(charges)
    bills = np.column_stack((bills, np.maximum(0, log_amount[:, :, None] - [3., 5.]).reshape(len(ids), 10) / 3))
    folds = [groups[:n] * 4 // (groups.max() + 1) if tag == 'contiguous' else allocation(groups[:n], tag, 4) for tag in TAGS]
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'design.npz', ids=ids, y=y, meta=fields, charges=bills, groups=groups, cells=cells,
                        prior=prior, folds=np.stack(folds), early=early)
    subprocess.run([str(ROOT / '.venv-neural/bin/python'), __file__, 'worker'], check=True)
    wrong = y != parent[:n]
    masks = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=later,
                 solo_mixed=known & (solo & awake & retail & services)[:n],
                 solo_zero_sleep=known & (solo & sleep & ~pos.any(1))[:n])

    def measure(v):
        return {k: count(v[:n], m, wrong) for k, m in masks.items()} | {'test': int(v[n:].sum())}

    results, decisions = {}, []
    for tag in TAGS:
        with np.load(OUT / f'{tag}.npz') as a:
            np.testing.assert_array_equal(a['ids'], ids)
            np.testing.assert_array_equal(a['y'], y)
            p, support = a['scores'], a['support']
        direct, additive, sham, conditioned = ((p >= 0) != parent[:, None]).T
        flags = dict(direct=direct, additive=additive, sham=sham, conditioned=conditioned,
                     distinct=conditioned & ~direct & ~additive & ~sham)
        decisions.append(flags)
        results[tag] = dict(correct=dict(zip(MODES, ((p[:n][known] >= 0) == y[known, None]).sum(0).tolist())),
                            matched_context_counts=support.tolist(), actions={k: measure(v) for k, v in flags.items()})
        print(tag, results[tag]['correct'], results[tag]['actions']['distinct'], flush=True)
    repeated = {k: np.count_nonzero([v[k] for v in decisions], axis=0) >= 2 for k in decisions[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611, splits=results, repeated={k: measure(v) for k, v in repeated.items()},
        method='Train a context network that modifies the scale and shift of both layers of the purchase '
               'encoder. The additive control shares inputs, normalization, archived offset and towers. '
               'For the placebo, preserve the actual registration contribution and replace the modulation '
               'input with a different booking matched on observable expenditure, sleeping, solo status '
               'and confidence direction and band. No held-order labels enter the model. The model only '
               'estimates conditional prediction patterns.'), indent=2) + '\n')
    print({k: measure(v) for k, v in repeated.items()}, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['worker']:
        worker()
    else:
        run()
