"""Compare pooled and interacting service tokens on full passenger rosters."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dec01_learn_receipt_token_relations'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/learn_receipt_token_relations_d01.json'
TAGS = ('service-tokens-37831', 'service-tokens-48449', 'contiguous')
MODES = ('separate_columns', 'shared_pool', 'relational_attention')


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(OUT / 'design.npz') as packet:
        ids, y, x, tokens, group, prior, folds, early = [packet[k] for k in
            ('ids', 'y', 'x', 'tokens', 'group', 'prior', 'folds', 'early')]
    labels = torch.tensor(y, dtype=torch.float32)
    context = torch.tensor(x, dtype=torch.float32)
    bills = torch.tensor(tokens, dtype=torch.float32)
    offset = torch.tensor(prior, dtype=torch.float32)

    class ReceiptNet(nn.Module):
        def __init__(self, mode):
            super().__init__()
            self.token = nn.Sequential(nn.Linear(tokens.shape[-1], 24), nn.LayerNorm(24), nn.SiLU(), nn.Linear(24, 20))
            self.manifest = nn.Sequential(nn.Linear(x.shape[1], 40), nn.LayerNorm(40), nn.SiLU(), nn.Linear(40, 20))
            self.mix = nn.MultiheadAttention(embed_dim=20, num_heads=4, batch_first=True, dropout=0.)
            self.mix_norm = nn.LayerNorm(20)
            self.flat = nn.Linear(5 * 20, 40)
            self.final = nn.Sequential(nn.Linear(60, 32), nn.LayerNorm(32), nn.SiLU(), nn.Linear(32, 1))
            self.mode = mode
            nn.init.zeros_(self.final[-1].weight)
            nn.init.zeros_(self.final[-1].bias)

        def forward(self, field, charge):
            people = self.manifest(field)
            services = self.token(charge)
            if self.mode == 0:
                pooled = self.flat(services.flatten(1))
            else:
                if self.mode == 2:
                    query = services + people[:, None, :]
                    delta, _ = self.mix(query, query, services, need_weights=False)
                    services = self.mix_norm(services + delta)
                pooled = torch.column_stack((services.mean(1), services.amax(1)))
            return self.final(torch.column_stack((people, pooled))).flatten()

    for i, (tag, fold) in enumerate(zip(TAGS, folds, strict=True)):
        p = np.full((len(ids), len(MODES)), np.nan)
        for k in range(5):
            train = np.flatnonzero(early & (fold != k))
            query = np.flatnonzero(fold == k) if k < 4 else np.arange(len(y), len(ids))
            assert not np.isin(group[train], group[query]).any()
            field = ((context - context[train].mean(0)) / context[train].std(0).clamp_min(.15)).clamp(-6, 6)
            for mode in range(len(MODES)):
                seed = 72383 + 19 * i + k
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                model = ReceiptNet(mode)
                optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.025)
                snapshots = []
                for epoch in range(24):
                    batches = np.array_split(rng.permutation(train), int(np.ceil(len(train) / 224)))
                    for rows in batches:
                        move = model(field[rows], bills[rows])
                        loss = F.binary_cross_entropy_with_logits(offset[rows] + move, labels[rows]) + .016 * move.square().mean()
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    if epoch in (13, 18, 23):
                        with torch.no_grad():
                            snapshots.append((offset[query] + model(field[query], bills[query])).numpy())
                p[query, mode] = np.mean(snapshots, axis=0)
                if mode:
                    # Token indices carry service identities. Reordering records preserves the set prediction.
                    with torch.no_grad():
                        a = field[query[:80]]
                        b = bills[query[:80]]
                        torch.testing.assert_close(model(a, b), model(a, b[:, [4, 0, 1, 3, 2]]), atol=1e-5, rtol=1e-5)
        assert np.isfinite(p).all()
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, p=p)
        print(tag, flush=True)


def run():
    import pandas as pd

    from age_hazard_evidence_n29 import ART, FEES, count
    from blind_neural_kernel_benchmark_d01 import allocation
    from paired_view_interactions_n28 import matrices
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, late, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{k}.csv') for k in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(y, frame.Transported.iloc[:n])
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    early = ~np.isin(group[:n], group[:n][late])
    solo = ~frame.PassengerId.str[:4].duplicated(keep=False).to_numpy()
    reg, _, berth, party = matrices(frame)
    fees = frame[FEES]
    amount = fees.fillna(0).to_numpy()
    log_amount = np.log1p(amount)
    missing = fees.isna().to_numpy()
    paid = amount > 0
    total = amount.sum(1, keepdims=True)
    relative = log_amount - log_amount.sum(1, keepdims=True) / paid.sum(1, keepdims=True).clip(1)
    identity = np.broadcast_to(np.eye(5), (len(frame), 5, 5))
    types = np.broadcast_to([0, 1, 1, 0, 0], amount.shape)
    local = np.stack((log_amount / 7, amount / total.clip(1), np.where(paid, relative / 3, 0), missing, paid, types), axis=2)
    tokens = np.concatenate((local, identity), axis=2)
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as packet:
        np.testing.assert_array_equal(packet['ids'], ids)
        prior = np.where(parent, 1., -1.) * packet['conf'].clip(.0001, 7)
    fields = np.column_stack((reg, berth, party, np.log1p(total) / 7, missing.sum(1) / 5, paid.sum(1) / 5, prior / 4))
    folds = [group[:n] * 4 // (group.max() + 1) if tag == 'contiguous' else allocation(group[:n], tag, 4) for tag in TAGS]
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'design.npz', ids=ids, y=y, x=fields, tokens=tokens, group=group, prior=prior,
                        folds=np.stack(folds), early=early)
    subprocess.run([str(ROOT / '.venv-neural/bin/python'), __file__, 'worker'], check=True)
    awake_mixed = frame.CryoSleep.eq(False).to_numpy() & paid[:, [1, 2]].any(1) & paid[:, [0, 3, 4]].any(1)
    sleep_zero = frame.CryoSleep.eq(True).to_numpy() & ~paid.any(1)
    wrong = y != parent[:n]
    scopes = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=late,
                  solo_awake_mixed=known & solo[:n] & awake_mixed[:n], solo_sleep_zero=known & solo[:n] & sleep_zero[:n])
    priority = solo & (awake_mixed | sleep_zero)

    def measure(a):
        return {k: count(a[:n], m, wrong) for k, m in scopes.items()} | {'test': int(a[n:].sum())}

    results, changes = {}, []
    for tag in TAGS:
        with np.load(OUT / f'{tag}.npz') as packet:
            np.testing.assert_array_equal(packet['ids'], ids)
            np.testing.assert_array_equal(packet['y'], y)
            p = packet['p']
        separate, pooled, linked = ((p >= 0) != parent[:, None]).T
        rules = dict(separate=separate, pooled=pooled, linked=linked, linked_only=linked & ~separate & ~pooled,
                     shared_only=pooled & linked & ~separate, priority=priority & linked & ~separate & ~pooled)
        selected, truth = p[:n][known], y[known, None]
        results[tag] = dict(correct=dict(zip(MODES, ((selected >= 0) == truth).sum(0).tolist())),
                            loss=dict(zip(MODES, (np.logaddexp(0, selected) - truth * selected).mean(0).tolist())),
                            actions={k: measure(a) for k, a in rules.items()})
        changes.append(rules)
        print(tag, results[tag]['correct'], results[tag]['actions']['linked_only'], flush=True)
    repeated = {k: np.count_nonzero([a[k] for a in changes], axis=0) >= 2 for k in changes[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611, splits=results, repeated={k: measure(v) for k, v in repeated.items()},
        method='Use the same service observations, registration, booking and archived offset in every arm. '
               'Compare separately indexed service columns, set pooling, and a context-conditioned multi-head '
               'attention over the five service records. Both set predictions are verified to be invariant '
               'to the order of the records. Exclude complete later bookings from all training labels and '
               'score their outcomes alongside ordinary group-disjoint outer validation. Test fits use the '
               'same early labeled pool with independent seeds.'), indent=2) + '\n')
    print({k: measure(v) for k, v in repeated.items()}, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['worker']:
        worker()
    else:
        run()
