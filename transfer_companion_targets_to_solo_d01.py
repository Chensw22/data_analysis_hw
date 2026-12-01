"""Learn solo corrections with training-only companion reconstruction targets."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dec01_transfer_companion_targets_to_solo'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/transfer_companion_targets_to_solo_d01.json'
TAGS = ('companion-target-86033', 'companion-target-70501', 'contiguous')
MODES = ('outcome_only', 'shuffled_marks', 'actual_marks', 'actual_marks_and_outcome')


def shuffled_targets(meta, group, multi, seed):
    donors = np.arange(len(group))
    rng = np.random.default_rng(seed)
    for cell in np.unique(meta[multi]):
        rows = np.flatnonzero(multi & (meta == cell))
        ordered = rows[np.lexsort((rng.random(len(rows)), group[rows]))]
        widest = np.unique(group[ordered], return_counts=True)[1].max()
        if 2 * widest <= len(ordered):
            donors[ordered] = np.roll(ordered, int(widest))
    shuffled = multi & (donors != np.arange(len(group)))
    assert np.all(group[shuffled] != group[donors[shuffled]])
    assert np.all(meta[shuffled] == meta[donors[shuffled]])
    return donors, shuffled


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(OUT / 'design.npz') as packet:
        ids, y, x, marks, group, solo, prior, strata, folds, early, reserved = [packet[key] for key in (
            'ids', 'y', 'x', 'marks', 'group', 'solo', 'prior', 'strata', 'folds', 'early', 'reserved')]

    class TransferNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(nn.Linear(x.shape[1], 48), nn.LayerNorm(48), nn.SiLU(),
                                         nn.Linear(48, 20), nn.LayerNorm(20), nn.SiLU())
            self.outcome = nn.Sequential(nn.Linear(22, 18), nn.SiLU(), nn.Linear(18, 1))
            self.context = nn.Linear(20, marks.shape[1])
            nn.init.zeros_(self.outcome[-1].weight)
            nn.init.zeros_(self.outcome[-1].bias)

        def forward(self, features, solo_status, offset):
            h = self.encoder(features)
            shift = self.outcome(torch.column_stack((h, solo_status, offset / 4))).flatten()
            return offset + shift, self.context(h), shift

    def train_model(mode, train_x, train_y, train_weights, train_solo, train_prior, aux, enabled, query_x, query_prior, seed):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = TransferNet()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0016, weight_decay=.015)
        result = []
        for epoch in range(24):
            for batch in np.array_split(rng.permutation(len(train_y)), int(np.ceil(len(train_y) / 192))):
                log_odds, guessed, shift = model(train_x[batch], train_solo[batch], train_prior[batch])
                log_loss = F.binary_cross_entropy_with_logits(log_odds, train_y[batch], reduction='none')
                target_loss = (log_loss * train_weights[batch]).mean() + .016 * shift.square().mean()
                active = enabled[batch]
                if mode and active.any():
                    width = marks.shape[1] if mode == 3 else marks.shape[1] - 1
                    target_loss += .22 * F.smooth_l1_loss(guessed[active, :width], aux[batch[active], :width])
                optimizer.zero_grad()
                target_loss.backward()
                optimizer.step()
            if epoch in (13, 18, 23):
                with torch.no_grad():
                    logits, _, _ = model(query_x, torch.ones(len(query_x)), query_prior)
                    result.append(logits.numpy())
        return np.mean(result, axis=0)

    for tag, fold in zip(TAGS, folds, strict=True):
        p = np.full((len(ids), len(MODES)), np.nan)
        used = []
        for k in range(5):
            train = np.flatnonzero(early & (fold[:len(y)] != k))
            q = np.flatnonzero(solo & ((reserved | (np.arange(len(ids)) >= len(y))) if k == 4
                                      else (~reserved & (np.arange(len(ids)) < len(y)) & (fold == k))))
            assert not np.isin(group[train], group[q]).any()
            assert not reserved[train].any()
            _, code = np.unique(group[train], return_inverse=True)
            size = np.bincount(code)[code]
            np.testing.assert_array_equal(size == 1, solo[train])
            totals = np.zeros((len(np.unique(code)), marks.shape[1]))
            np.add.at(totals, code, marks[train])
            target = (totals[code] - marks[train]) / np.maximum(size[:, None] - 1, 1)
            donors, able = shuffled_targets(strata[train], group[train], size > 1, 51511 + k)
            assert able.sum() > 0
            target = (target - target[able].mean(0)) / target[able].std(0).clip(.20)
            scaled = ((x - x[train].mean(0)) / x[train].std(0).clip(.13)).clip(-6, 6)
            source = torch.tensor(scaled, dtype=torch.float32)
            y_tensor = torch.tensor(y[train], dtype=torch.float32)
            weights = torch.tensor(np.where(solo[train], 1., .7), dtype=torch.float32)
            solo_tensor = torch.tensor(solo[train], dtype=torch.float32)
            offset = torch.tensor(prior, dtype=torch.float32)
            used.append([len(train), int((size > 1).sum()), int(able.sum())])
            for j in range(len(MODES)):
                targets = torch.tensor(target[donors] if j == 1 else target, dtype=torch.float32)
                p[q, j] = train_model(j, source[train], y_tensor, weights, solo_tensor, offset[train], targets,
                                      able, source[q], offset[q], 73093 + k)
        np.testing.assert_array_equal(np.isfinite(p).all(1), solo)
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, p=p, used=used)
        print(tag, used, flush=True)


def run():
    import pandas as pd

    from age_hazard_evidence_n29 import ART, FEES, count
    from blind_neural_kernel_benchmark_d01 import allocation
    from paired_view_interactions_n28 import matrices
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f) for f in ('train.csv', 'test.csv')], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    size = frame.groupby(group).PassengerId.transform('size').to_numpy()
    solo = size == 1
    reserved = np.isin(group, group[:n][later])
    early = ~reserved[:n]
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as archive:
        np.testing.assert_array_equal(archive['ids'], ids)
        prior = np.where(parent, 1., -1.) * archive['conf'].clip(.0001, 7)
    registration, bills, cabin, _ = matrices(frame)
    raw = np.column_stack((registration, bills, cabin))
    fees = frame[FEES]
    # The focal individual is removed from all targets in the worker.
    # The final column is an optional supervised target from companion outcomes.
    marks = np.column_stack((np.log1p(fees.fillna(0)) / 6., fees.isna(), frame.CryoSleep.eq(True),
                             frame.CryoSleep.isna(), frame.Age.fillna(28) / 50., frame.Age.isna(),
                             frame.HomePlanet.eq('Earth'), frame.HomePlanet.eq('Mars'),
                             np.r_[y, np.zeros(len(ids) - n)]))
    strata = pd.factorize(pd.MultiIndex.from_arrays((frame.HomePlanet.fillna('?'),
                         frame.Cabin.str[0].fillna('?'), size.clip(1, 4))))[0]
    folds = [group * 4 // (group.max() + 1) if tag == 'contiguous' else allocation(group, tag, 4) for tag in TAGS]
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'design.npz', ids=ids, y=y, x=raw, marks=marks, group=group, solo=solo,
                        prior=prior, strata=strata, folds=np.stack(folds), early=early, reserved=reserved)
    subprocess.run([str(ROOT / '.venv-neural/bin/python'), __file__, 'worker'], check=True)
    wrong = parent[:n] != y
    scopes = dict(all_solo=known & solo[:n], common_solo=known & common[:n] & solo[:n],
                  persistent_solo=known & persistent[:n] & solo[:n], later_solo=later & solo[:n])
    assert (scopes['common_solo'] & wrong).sum() == 782
    assert (scopes['persistent_solo'] & wrong).sum() == 406

    def measure(v):
        return {name: count(v[:n], area, wrong) for name, area in scopes.items()} | {'test': int(v[n:].sum())}

    results, changes = {}, []
    for tag in TAGS:
        with np.load(OUT / f'{tag}.npz') as archive:
            np.testing.assert_array_equal(ids, archive['ids'])
            np.testing.assert_array_equal(y, archive['y'])
            p, used = archive['p'], archive['used']
        ordinary, shuffle, real, supervised = (solo[:, None] & ((p >= 0) != parent[:, None])).T
        actions = dict(ordinary=ordinary, observed=real, supervised=supervised,
                       real_only=real & ~ordinary & ~shuffle,
                       label_increment=supervised & ~real & ~ordinary & ~shuffle,
                       confirmed=real & supervised & ~ordinary & ~shuffle)
        changes.append(actions)
        compare = scopes['all_solo']
        results[tag] = dict(correct=dict(zip(MODES, ((p[:n][compare] >= 0) == y[compare, None]).sum(0).tolist())),
                            actions={k: measure(v) for k, v in actions.items()}, learning_sizes=used.tolist())
        print(tag, results[tag]['correct'], results[tag]['actions']['real_only'], flush=True)
    repeated = {name: np.count_nonzero([a[name] for a in changes], axis=0) >= 2 for name in changes[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611, splits=results,
        repeated={name: measure(v) for name, v in repeated.items()},
        method='All variants learn passenger outcomes using the same features, weighting, fixed archived offset, '
               'and neural architecture. A shared representation also learns co-travellers’ manifests in the '
               'multi-person training orders, with matched placebo targets and an optional co-traveller '
               'outcome target. Only solo passengers are queried. All companions used for auxiliary targets are '
               'within each training fold, and reserved later bookings are never used in training. The archived '
               'offset was selected using earlier local experiments.'), indent=2) + '\n')
    print({name: measure(v) for name, v in repeated.items()}, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['worker']:
        worker()
    else:
        run()
