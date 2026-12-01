"""Train contextual retrieval over distinct booking memories and feature views."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dec01_learn_cross_view_retrieval_residuals'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/learn_cross_view_retrieval_residuals_d01.json'
TAGS = ('retrieval-distinct-45821', 'retrieval-distinct-58549', 'contiguous')
MODES = ('personal', 'fixed_retrieval', 'shared_metric', 'separate_metrics')
NEIGHBORS = 16


def candidates(x, groups, source, dest):
    from scipy.spatial.distance import cdist

    assert not np.isin(groups[source], groups[dest]).any()
    assert np.unique(groups[source]).size >= NEIGHBORS
    shortlist = min(80, len(source))
    offsets = np.empty((len(dest), NEIGHBORS), int)
    distances = np.empty_like(offsets, dtype=float)
    for start in range(0, len(dest), 128):
        end = min(start + 128, len(dest))
        distance = cdist(x[dest[start:end]], x[source], 'sqeuclidean') / x.shape[1]
        local = np.argpartition(distance, shortlist - 1, axis=1)[:, :shortlist]
        local = np.take_along_axis(local, np.argsort(np.take_along_axis(distance, local, axis=1), axis=1), axis=1)
        for j, near in enumerate(local):
            _, first = np.unique(groups[source[near]], return_index=True)
            which = near[np.sort(first)[:NEIGHBORS]]
            if len(which) != NEIGHBORS:
                order = np.argsort(distance[j], kind='stable')
                _, unique = np.unique(groups[source[order]], return_index=True)
                which = order[np.sort(unique)[:NEIGHBORS]]
            offsets[start + j] = source[which]
            distances[start + j] = distance[j, which] - distance[j, which[0]]
    assert not (groups[offsets] == groups[dest, None]).any()
    return offsets, distances


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(OUT / 'design.npz') as packet:
        ids, y, raw, widths, groups, prior, folds, banks, early = [packet[k] for k in
            ('ids', 'y', 'raw', 'widths', 'groups', 'prior', 'folds', 'banks', 'early')]
    labels = torch.tensor(y, dtype=torch.float32)
    offset = torch.tensor(prior, dtype=torch.float32)
    known_residual = labels - offset[:len(y)].sigmoid()
    boundaries = np.r_[0, np.cumsum(widths)]

    class MetricNet(nn.Module):
        def __init__(self, mode):
            super().__init__()
            self.mode = mode
            self.together = nn.Linear(raw.shape[1], 12)
            self.views = nn.ModuleList(nn.Linear(int(size), 12) for size in widths)
            self.readout = nn.Sequential(nn.Linear(raw.shape[1] + 10, 48), nn.LayerNorm(48), nn.SiLU(),
                                         nn.Linear(48, 20), nn.SiLU(), nn.Linear(20, 1))
            nn.init.zeros_(self.readout[-1].weight)
            nn.init.zeros_(self.readout[-1].bias)

        def forward(self, x, rows, indexes, distances):
            self_features = x[rows]
            summary = torch.zeros((len(rows), 9), dtype=x.dtype)
            if self.mode:
                vectors = []
                for view, (j, d) in enumerate(zip(indexes, distances, strict=True)):
                    distance = d
                    if self.mode >= 2:
                        if self.mode == 2:
                            query, neighbor = self.together(self_features), self.together(x[j])
                        else:
                            start, stop = boundaries[view:view + 2]
                            query = self.views[view](self_features[:, start:stop])
                            neighbor = self.views[view](x[j, start:stop])
                        distance = distance + (query[:, None, :].tanh() - neighbor.tanh()).square().mean(2)
                    w = (-2 * distance).softmax(1)
                    vectors.extend(((w * known_residual[j]).sum(1), (w * labels[j]).sum(1) - .5,
                                    w.square().sum(1)))
                summary = torch.column_stack(vectors)
            return self.readout(torch.column_stack((self_features, offset[rows] / 4, summary))).flatten()

    for i, tag in enumerate(TAGS):
        fold = folds[i]
        p = np.full((len(ids), len(MODES)), np.nan)
        for k in range(5):
            train = np.flatnonzero(early & (fold != k))
            query = np.flatnonzero(fold == k) if k < 4 else np.arange(len(y), len(ids))
            assert not np.isin(groups[train], groups[query]).any()
            z = ((raw - raw[train].mean(0)) / raw[train].std(0).clip(.15)).clip(-5, 5)
            x = torch.tensor(z, dtype=torch.float32)
            views = np.split(z, np.cumsum(widths)[:-1], axis=1)
            sides = banks[i, train]
            ask_ids = [np.empty((len(train), NEIGHBORS), int) for _ in views]
            ask_dist = [np.empty((len(train), NEIGHBORS)) for _ in views]
            query_ids, query_dist = [], []
            for b in (0, 1):
                memory, readout = train[sides == b], train[sides != b]
                qidx, qdist = [], []
                for a, design in enumerate(views):
                    ix, dist = candidates(design, groups, memory, np.r_[readout, query])
                    ask_ids[a][sides != b], ask_dist[a][sides != b] = ix[:len(readout)], dist[:len(readout)]
                    qidx.append(torch.tensor(ix[len(readout):]))
                    qdist.append(torch.tensor(dist[len(readout):], dtype=torch.float32))
                query_ids.append(qidx)
                query_dist.append(qdist)
            train_index = [torch.tensor(v) for v in ask_ids]
            train_dist = [torch.tensor(v, dtype=torch.float32) for v in ask_dist]
            for mode in range(len(MODES)):
                seed = 78403 + 19 * i + k
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                model = MetricNet(mode)
                optimizer = torch.optim.AdamW(model.parameters(), lr=.0016, weight_decay=.02)
                snapshots = []
                for epoch in range(23):
                    for j in np.array_split(rng.permutation(len(train)), int(np.ceil(len(train) / 224))):
                        rows = train[j]
                        shift = model(x, rows, [v[j] for v in train_index], [v[j] for v in train_dist])
                        loss = F.binary_cross_entropy_with_logits(offset[rows] + shift, labels[rows]) + .016 * shift.square().mean()
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    if epoch in (12, 17, 22):
                        with torch.no_grad():
                            for ni, nd in zip(query_ids, query_dist, strict=True):
                                snapshots.append((offset[query] + model(x, query, ni, nd)).sigmoid().numpy())
                p[query, mode] = np.mean(snapshots, axis=0)
            print(tag, k, flush=True)
        assert np.isfinite(p).all()
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, p=p)


def run():
    import pandas as pd

    from age_hazard_evidence_n29 import ART, FEES, count
    from blind_neural_kernel_benchmark_d01 import allocation
    from paired_view_interactions_n28 import matrices
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, late, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{v}.csv') for v in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(y, frame.Transported.iloc[:n])
    groups = frame.PassengerId.str[:4].astype(int).to_numpy()
    early = ~np.isin(groups[:n], groups[:n][late])
    reg, bills, berth, party = matrices(frame)
    views = (reg, bills, np.column_stack((berth, party)))
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as packet:
        np.testing.assert_array_equal(packet['ids'], ids)
        prior = np.where(parent, 1., -1.) * packet['conf'].clip(.0001, 7.)
    folds = [groups[:n] * 4 // (groups.max() + 1) if tag == 'contiguous' else allocation(groups[:n], tag, 4) for tag in TAGS]
    banks = [allocation(groups[:n], tag + '-memory', 2) for tag in TAGS]
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'design.npz', ids=ids, y=y, raw=np.column_stack(views), widths=[v.shape[1] for v in views],
                        groups=groups, prior=prior, folds=folds, banks=banks, early=early)
    subprocess.run([str(ROOT / '.venv-neural/bin/python'), __file__, 'worker'], check=True)
    solo = ~frame.PassengerId.str[:4].duplicated(keep=False).to_numpy()
    paid = frame[FEES].gt(0).to_numpy()
    mixed = frame.CryoSleep.eq(False).to_numpy() & paid[:, [1, 2]].any(1) & paid[:, [0, 3, 4]].any(1)
    zero_sleep = frame.CryoSleep.eq(True).to_numpy() & ~paid.any(1)
    wrong = y != parent[:n]
    scopes = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=late,
                  solo_mixed=known & solo[:n] & mixed[:n], solo_zero_sleep=known & solo[:n] & zero_sleep[:n])

    def measure(flag):
        return {k: count(flag[:n], m, wrong) for k, m in scopes.items()} | {'test': int(flag[n:].sum())}

    results, changes = {}, []
    for tag in TAGS:
        with np.load(OUT / f'{tag}.npz') as packet:
            np.testing.assert_array_equal(packet['ids'], ids)
            np.testing.assert_array_equal(packet['y'], y)
            p = packet['p']
        own, fixed, shared, separate = ((p >= .5) != parent[:, None]).T
        rules = dict(own=own, fixed=fixed, shared=shared, separate=separate,
                     separate_only=separate & ~own & ~fixed & ~shared,
                     jointly_learned=separate & shared & ~own & ~fixed)
        changes.append(rules)
        results[tag] = dict(correct=dict(zip(MODES, ((p[:n][known] >= .5) == y[known, None]).sum(0).tolist())),
                            actions={k: measure(v) for k, v in rules.items()})
        print(tag, results[tag]['correct'], results[tag]['actions']['separate_only'], flush=True)
    repeated = {k: np.count_nonzero([r[k] for r in changes], axis=0) >= 2 for k in changes[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611, splits=results, repeated={k: measure(v) for k, v in repeated.items()},
        method='Build three memories by registration, own spending, and berth with booking context. Keep at most '
               'one entry per booking in each view. Each training example only retrieves from the opposite half '
               'of the outer training bookings. Query both halves and average. The outcome model sees the same '
               'archived probability offset across all arms, then successively adds fixed-neighbor residual '
               'summaries, a learned common metric, or a separate metric for every feature block. Reserve all '
               'later labels. The comparable test fits use different memory splits and seeds.'), indent=2) + '\n')
    print({k: measure(v) for k, v in repeated.items()}, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['worker']:
        worker()
    else:
        run()
