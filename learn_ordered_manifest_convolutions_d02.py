"""Learn context from ordered cabin and booking sequences without using neighbor outcomes."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dec02_learn_ordered_manifest_convolutions'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/learn_ordered_manifest_convolutions_d02.json'
TAGS = ('ordered-convolutions-18257', 'ordered-convolutions-81349', 'contiguous')
MODES = ('individual', 'unordered_bag', 'shuffled_convolution', 'ordered_convolution')
OFFSETS = np.r_[np.arange(-8, 0), np.arange(1, 9)]


def path_window(positions, coordinates, values):
    indices = positions[:, None] + OFFSETS
    valid = (indices >= 0) & (indices < len(coordinates))
    expanded = indices.clip(0, len(coordinates) - 1)
    distance = coordinates[expanded] - coordinates[positions, None]
    gap = np.log1p(abs(distance)) / 4
    features = np.concatenate((values[expanded], gap[:, :, None], valid[:, :, None]), axis=2)
    return np.where(valid[:, :, None], features, 0.)


def prepare_paths(frame, group, marks):
    import pandas as pd

    order, code = np.unique(group, return_inverse=True)
    grouped = np.zeros((len(order), marks.shape[1]))
    np.add.at(grouped, code, marks)
    grouped /= np.bincount(code)[:, None]
    boarding = path_window(code, order, grouped)

    cabin = frame.Cabin.str.split('/', expand=True)
    track = (cabin[0] + cabin[2]).fillna('?').to_numpy()
    number = pd.to_numeric(cabin[1]).to_numpy()
    berths = np.zeros_like(boarding)
    for cell in np.unique(track):
        rows = np.flatnonzero((track == cell) & np.isfinite(number))
        if not len(rows):
            continue
        _, inverse, size = np.unique(group[rows], return_inverse=True, return_counts=True)
        located = np.zeros(len(size))
        np.add.at(located, inverse, number[rows])
        means = np.zeros((len(size), marks.shape[1]))
        np.add.at(means, inverse, marks[rows])
        located /= size
        means /= size[:, None]
        arrange = np.argsort(located, kind='stable')
        positions = np.argsort(arrange)[inverse]
        berths[rows] = path_window(positions, located[arrange], means[arrange])
    return np.stack((boarding, berths), axis=1).astype(np.float32)


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(OUT / 'design.npz') as packet:
        ids, y, features, paths, group, prior, folds, early = [packet[k] for k in
            ('ids', 'y', 'features', 'paths', 'group', 'prior', 'folds', 'early')]
    rng = np.random.default_rng(56117)
    permutation = np.argsort(rng.uniform(size=paths.shape[:3]), axis=2)
    ordinary, shuffled = [torch.tensor(v) for v in
                          (paths, np.take_along_axis(paths, permutation[:, :, :, None], axis=2))]
    label = torch.tensor(y, dtype=torch.float32)
    anchor = torch.tensor(prior, dtype=torch.float32)
    n = len(y)

    class Classifier(nn.Module):
        def __init__(self, mode):
            super().__init__()
            self.mode = mode
            self.person = nn.Sequential(nn.Linear(features.shape[1], 48), nn.LayerNorm(48), nn.SiLU(),
                                        nn.Linear(48, 32), nn.SiLU())
            self.path = nn.Conv1d(paths.shape[-1], 14, 1)
            self.local = nn.Conv1d(14, 14, 3, padding=1)
            self.wide = nn.Conv1d(14, 14, 3, padding=2, dilation=2)
            self.head = nn.Sequential(nn.Linear(32 + 4 * 14, 32), nn.LayerNorm(32), nn.SiLU(), nn.Linear(32, 1))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

        def forward(self, raw, road):
            x = self.person(raw)
            if self.mode:
                layout = road.reshape(-1, road.shape[-2], road.shape[-1]).transpose(1, 2)
                valid = layout[:, -1:, :]
                v = F.silu(self.path(layout)) * valid
                if self.mode > 1:
                    v = F.silu(v + self.local(v)) * valid
                    v = F.silu(v + self.wide(v)) * valid
                pooled = torch.cat((v.sum(2) / valid.sum(2).clamp_min(1), v.amax(2)), dim=1)
                context = pooled.reshape(len(raw), -1)
            else:
                context = x.new_zeros((len(raw), 4 * 14))
            return self.head(torch.cat((x, context), dim=1)).flatten()

    for i, (tag, fold) in enumerate(zip(TAGS, folds, strict=True)):
        scores = np.full((len(ids), len(MODES)), np.nan)
        for k in range(5):
            train = np.flatnonzero(early & (fold != k))
            query = np.flatnonzero(fold == k) if k < 4 else np.arange(n, len(ids))
            assert not np.isin(group[train], group[query]).any()
            own = torch.tensor(((features - features[train].mean(0)) / features[train].std(0).clip(.15)).clip(-6, 6),
                               dtype=torch.float32)
            for mode in range(len(MODES)):
                seed = 44599 + 19 * i + k
                torch.manual_seed(seed)
                rnd = np.random.default_rng(seed)
                model = Classifier(mode)
                road = shuffled if mode == 2 else ordinary
                optimizer = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=.022)
                snapshots = []
                for epoch in range(24):
                    for t in np.array_split(rnd.permutation(train), int(np.ceil(len(train) / 224))):
                        adjustment = model(own[t], road[t])
                        loss = F.binary_cross_entropy_with_logits(anchor[t] + adjustment, label[t]) + .019 * adjustment.square().mean()
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    if epoch in (14, 19, 23):
                        with torch.no_grad():
                            snapshots.append((anchor[query] + model(own[query], road[query])).numpy())
                scores[query, mode] = np.mean(snapshots, axis=0)
        assert np.isfinite(scores).all()
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, logits=scores)
        print(tag, flush=True)


def run():
    import pandas as pd

    from age_hazard_evidence_n29 import ART, FEES, count
    from blind_neural_kernel_benchmark_d01 import allocation
    from paired_view_interactions_n28 import matrices
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{c}.csv', usecols=lambda a: a != 'Name')
                       for c in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(y, frame.Transported.iloc[:n])
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    early = known & ~np.isin(group[:n], group[:n][later])
    fees = frame[FEES].to_numpy(float)
    observed = fees > 0
    sleep = frame.CryoSleep.eq(True).to_numpy()
    age = frame.Age.fillna(28).to_numpy()
    size = frame.PassengerId.str[:4].map(frame.PassengerId.str[:4].value_counts()).to_numpy()
    marks = np.column_stack((frame.HomePlanet.eq('Earth'), frame.HomePlanet.eq('Europa'),
                             frame.Destination.eq('TRAPPIST-1e'), frame.VIP.eq(True), sleep,
                             frame.CryoSleep.isna(), age / 40, age < 13, np.log1p(size) / 2,
                             observed, np.log1p(np.nan_to_num(fees)) / 8, np.isnan(fees)))
    paths = prepare_paths(frame, group, marks)
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as z:
        np.testing.assert_array_equal(z['ids'], ids)
        prior = np.where(parent, 1., -1.) * z['conf'].clip(.0001, 7)
    features = np.column_stack((*matrices(frame), prior / 4))
    folds = [group[:n] * 4 // (group.max() + 1) if tag == 'contiguous' else allocation(group[:n], tag, 4) for tag in TAGS]
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'design.npz', ids=ids, y=y, group=group, prior=prior, folds=np.stack(folds), early=early,
                        features=features, paths=paths)
    subprocess.run([str(ROOT / '.venv-neural/bin/python'), __file__, 'worker'], check=True)

    wrong = y != parent[:n]
    mixed = observed[:, [1, 2]].any(1) & observed[:, [0, 3, 4]].any(1)
    zero = ~observed.any(1) & sleep
    scope = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=later,
                 solo_mixed=known & (size[:n] == 1) & mixed[:n], solo_zero_sleep=known & (size[:n] == 1) & zero[:n])

    def measure(v):
        return {k: count(v[:n], mask, wrong) for k, mask in scope.items()} | {'test': int(v[n:].sum())}

    results, choices = {}, []
    for tag in TAGS:
        with np.load(OUT / f'{tag}.npz') as z:
            np.testing.assert_array_equal(z['ids'], ids)
            np.testing.assert_array_equal(z['y'], y)
            p = z['logits']
        base, bag, sham, ordered = ((p >= 0) != parent[:, None]).T
        options = dict(individual=base, bag=bag, shuffled=sham, ordered=ordered,
                       distinct=ordered & ~base & ~bag & ~sham)
        choices.append(options)
        z, target = p[:n][known], y[known, None]
        results[tag] = dict(correct=dict(zip(MODES, ((z >= 0) == target).sum(0).tolist())),
                            log_loss=dict(zip(MODES, (np.logaddexp(0, z) - target * z).mean(0).tolist())),
                            actions={k: measure(v) for k, v in options.items()})
        print(tag, results[tag]['correct'], results[tag]['actions']['distinct'], flush=True)
    repeated = {k: np.count_nonzero([r[k] for r in choices], axis=0) >= 2 for k in choices[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611, splits=results, repeated={k: measure(v) for k, v in repeated.items()},
        method='Use the same eight earlier and eight later distinct booking marks on the boarding-number and '
               'cabin-track paths. Both exclude the focal booking. Compare no context, an unordered bank, '
               'the actual ordered convolution and a placebo permutation of the exact same neighbors. '
               'The model learns dilated 1D convolution filters with supervised outcomes from training '
               'orders and uses neighbor observed features only. All arms share the same archived '
               'confidence anchor, and every training split excludes later outcomes. Test seeds differ.'), indent=2) + '\n')
    print({k: measure(v) for k, v in repeated.items()}, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['worker']:
        worker()
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            run()
