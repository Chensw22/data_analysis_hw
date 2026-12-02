"""Learn from unlabeled links between different passenger bookings."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dec02_cross_view_passenger_graph'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/learn_cross_view_passenger_graph_d02.json'
TAGS = ('cross-view-graph-16447', 'cross-view-graph-42767', 'contiguous')
MODES = ('individual', 'direct_neighbors', 'shuffled_second_hop', 'actual_second_hop')
VIEWS = ('registration', 'receipts', 'berth_and_booking')
NEIGHBORS = 5


def graph_for_view(view, group, tie):
    from scipy.spatial.distance import cdist

    graph = np.empty((len(view), NEIGHBORS), dtype=np.int32)
    for rows in np.array_split(np.arange(len(view)), int(np.ceil(len(view) / 128))):
        distance = cdist(view[rows], view, metric='sqeuclidean')
        distance += tie
        distance[group[rows, None] == group] = np.inf
        for step in range(NEIGHBORS):
            nearest = distance.argmin(1)
            graph[rows, step] = nearest
            distance[group[nearest, None] == group] = np.inf
    bookings = np.sort(group[graph], axis=1)
    assert (bookings != group[:, None]).all() and (np.diff(bookings, axis=1) > 0).all()
    return graph


def sham_at_donor(group, stratum):
    """Reassign donor context within an observed profile while keeping donor own features."""
    rng = np.random.default_rng(92357)
    permutation = np.arange(len(group))
    for code in np.unique(stratum):
        rows = np.flatnonzero(stratum == code)
        rows = rng.permutation(rows)
        rows = rows[np.argsort(group[rows], kind='stable')]
        largest_booking = np.unique(group[rows], return_counts=True)[1].max()
        if 2 * largest_booking <= len(rows):
            permutation[rows] = np.roll(rows, largest_booking)
    np.testing.assert_array_equal(np.sort(permutation), np.arange(len(group)))
    np.testing.assert_array_equal(stratum, stratum[permutation])
    assert not ((group == group[permutation]) & (permutation != np.arange(len(group)))).any()
    return permutation


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(OUT / 'design.npz') as packet:
        ids, y, group, features, graph, permutation, prior, folds, early = [packet[k] for k in
            ('ids', 'y', 'group', 'features', 'graph', 'permutation', 'prior', 'folds', 'early')]
    graph = torch.tensor(graph, dtype=torch.long)
    label = torch.tensor(y, dtype=torch.float32)
    anchor = torch.tensor(prior, dtype=torch.float32)
    width = 24
    n = len(y)

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.person = nn.Sequential(nn.Linear(features.shape[1], width), nn.LayerNorm(width), nn.SiLU())
            self.context = nn.ModuleList(nn.Linear(features.shape[1], width) for _ in VIEWS)
            self.mix = nn.Sequential(nn.Linear(width * (1 + len(VIEWS)), width), nn.LayerNorm(width), nn.SiLU())
            self.head = nn.Sequential(nn.Linear(width * (1 + len(VIEWS)) + 1, width), nn.LayerNorm(width),
                                      nn.SiLU(), nn.Linear(width, 1))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

        def encode(self, person, summary):
            context = [F.silu(layer(summary[:, i])) for i, layer in enumerate(self.context)]
            return self.mix(torch.cat([self.person(person), *context], dim=1))

        def forward(self, rows, raw, summary, alternative, mode):
            own_summary = summary[rows] if mode else torch.zeros_like(summary[rows])
            own = self.encode(raw[rows], own_summary)
            if mode >= 2:
                edges = graph[rows]
                donors, inverse = torch.unique(edges, return_inverse=True)
                encoded = self.encode(raw[donors], alternative[donors])
                context = encoded[inverse].mean(2).flatten(1)
            else:
                context = raw.new_zeros((len(rows), width * len(VIEWS)))
            return self.head(torch.cat((own, context, anchor[rows, None] / 4), dim=1)).flatten()

    for split, (tag, fold) in enumerate(zip(TAGS, folds, strict=True)):
        scores = np.full((len(ids), len(MODES)), np.nan)
        for k in range(5):
            train = np.flatnonzero(early & (fold != k))
            query = np.flatnonzero(fold == k) if k < 4 else np.arange(n, len(ids))
            assert not np.isin(group[train], group[query]).any()
            raw = torch.tensor(((features - features[train].mean(0)) / features[train].std(0).clip(.15)).clip(-6, 6),
                               dtype=torch.float32)
            summary = raw[graph].mean(2)
            shuffled = summary[permutation]
            for mode in range(len(MODES)):
                seed = 13829 + 17 * split + k
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                model = Classifier()
                donor_summary = shuffled if mode == 2 else summary
                optimizer = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=.024)
                snapshots = []
                for epoch in range(20):
                    for batch in np.array_split(rng.permutation(train), int(np.ceil(len(train) / 256))):
                        adjustment = model(batch, raw, summary, donor_summary, mode)
                        loss = F.binary_cross_entropy_with_logits(anchor[batch] + adjustment, label[batch])
                        loss = loss + .02 * adjustment.square().mean()
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    if epoch in (11, 15, 19):
                        with torch.no_grad():
                            logits = [anchor[b] + model(b, raw, summary, donor_summary, mode)
                                      for b in np.array_split(query, int(np.ceil(len(query) / 512)))]
                            snapshots.append(torch.cat(logits).numpy())
                scores[query, mode] = np.mean(snapshots, axis=0)
        assert np.isfinite(scores).all()
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, logits=scores)
        print('fitted', tag, flush=True)


def run():
    import pandas as pd

    from age_hazard_evidence_n29 import ART, FEES, count
    from blind_neural_kernel_benchmark_d01 import allocation
    from paired_view_interactions_n28 import matrices
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{part}.csv', usecols=lambda field: field != 'Name')
                       for part in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(y, frame.Transported.iloc[:n])
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    early = known & ~np.isin(group[:n], group[:n][later])
    observed = frame[FEES].gt(0).to_numpy()
    sleep = frame.CryoSleep.eq(True).to_numpy()
    size = np.bincount(group)[group]
    raw = matrices(frame)
    features = np.column_stack(raw)
    assert np.isfinite(features).all()
    raw_views = (*raw[:2], np.column_stack(raw[2:]))
    tie = np.random.default_rng(68383).uniform(0, 1.e-9, len(ids))
    graph = np.stack([graph_for_view(view / view.std(0).clip(.35), group, tie) for view in raw_views], axis=1)
    any_fee = observed.any(1)
    origin = pd.factorize(frame.HomePlanet, use_na_sentinel=False)[0]
    sleep_state = pd.factorize(frame.CryoSleep, use_na_sentinel=False)[0]
    context = origin * 12 + sleep_state * 4 + 2 * any_fee + (size > 1)
    permutation = sham_at_donor(group, context)
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as z:
        np.testing.assert_array_equal(z['ids'], ids)
        prior = np.where(parent, 1., -1.) * z['conf'].clip(.0001, 7)
    folds = [group[:n] * 4 // (group.max() + 1) if tag == 'contiguous' else allocation(group[:n], tag, 4)
             for tag in TAGS]
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'design.npz', ids=ids, y=y, group=group, features=features, graph=graph,
                        permutation=permutation, prior=prior, folds=np.stack(folds), early=early)
    print('passengers', len(ids), 'moved placebo donor states', np.count_nonzero(permutation != np.arange(len(ids))), flush=True)
    subprocess.run([str(ROOT / '.venv-neural/bin/python'), __file__, 'worker'], check=True)

    wrong = y != parent[:n]
    mixed = ~sleep & observed[:, [1, 2]].any(1) & observed[:, [0, 3, 4]].any(1)
    zero = ~any_fee & sleep
    scope = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=later,
                 solo_mixed=known & (size[:n] == 1) & mixed[:n], solo_zero_sleep=known & (size[:n] == 1) & zero[:n])

    def measure(actions):
        return {key: count(actions[:n], mask, wrong) for key, mask in scope.items()} | {'test': int(actions[n:].sum())}

    results, choices = {}, []
    for tag in TAGS:
        with np.load(OUT / f'{tag}.npz') as z:
            np.testing.assert_array_equal(z['ids'], ids)
            np.testing.assert_array_equal(z['y'], y)
            logits = z['logits']
        changes = (logits >= 0) != parent[:, None]
        options = dict(zip(MODES, changes.T, strict=True))
        options['distinct'] = changes[:, -1] & ~changes[:, :-1].any(1)
        choices.append(options)
        p, target = logits[:n][known], y[known, None]
        results[tag] = dict(correct=dict(zip(MODES, ((p >= 0) == target).sum(0).tolist())),
                            log_loss=dict(zip(MODES, (np.logaddexp(0, p) - target * p).mean(0).tolist())),
                            actions={key: measure(value) for key, value in options.items()})
        print(tag, results[tag]['correct'], results[tag]['actions']['distinct'], flush=True)
    repeated = {key: np.count_nonzero([r[key] for r in choices], axis=0) >= 2 for key in choices[0]}
    repeated_counts = {key: measure(value) for key, value in repeated.items()}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611, roster=len(ids), relationships=VIEWS,
        neighbors_per_view=NEIGHBORS, shuffled_donor_states=int(np.count_nonzero(permutation != np.arange(len(ids)))),
        splits=results, repeated=repeated_counts,
        method='Choose five different outside bookings independently in each of three views using only observed features. '
               'Use the whole unlabeled roster for fixed affinities. Aggregate neighbor raw features separately by view. '
               'A second supervised layer reuses each donor encoding, making its prediction sensitive to combinations of paths. '
               'In the sham arm only the donor neighborhood summaries are permuted within observed origin, sleep, spend '
               'and booking size categories. Donor raw features and root neighbor summaries are identical between both arms. '
               'The archived margin is shared by the root heads and never enters transmitted features. '
               'Each supervised split excludes both query bookings and the later-label holdout.'), indent=2) + '\n')
    print('repeated', repeated_counts, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['worker']:
        worker()
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            run()
