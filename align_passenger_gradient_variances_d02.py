"""Align classification gradients across boarding periods within passenger archetypes."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dec02_align_passenger_gradient_variances'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/align_passenger_gradient_variances_d02.json'
MODEL_MODES = ('plain', 'shuffled_period', 'true_period')
PAPER = 'https://proceedings.mlr.press/v162/rame22a.html'
REGIMES = ('awake_mixed', 'sleep_no_positive', 'other')
VARIANCE_WEIGHT = 18.


def permuted_periods(group, regime, period, seed):
    """Keep the size and counts of each regime fixed when assigning spurious periods."""
    _, inverse, size = np.unique(group, return_inverse=True, return_counts=True)
    counts = np.zeros((len(size), len(REGIMES)), dtype=int)
    np.add.at(counts, (inverse, regime), 1)
    all_periods = np.zeros(len(size), dtype=int)
    all_periods[inverse] = period
    np.testing.assert_array_equal(all_periods[inverse], period)
    _, stratum = np.unique(counts, axis=0, return_inverse=True)
    rng = np.random.default_rng(seed)
    permuted = all_periods.copy()
    for cell in np.unique(stratum):
        part = np.flatnonzero(stratum == cell)
        permuted[part] = rng.permutation(all_periods[part])
    return permuted[inverse]


def environment_weights(regime, period):
    memberships = []
    for j in range(len(REGIMES)):
        cells = np.stack([(regime == j) & (period == i) for i in np.unique(period)])
        counts = cells.sum(1)
        use = counts >= 35
        if use.sum() >= 2:
            memberships.append((cells[use] / counts[use, None]).astype(np.float32))
    if not memberships:
        raise ValueError('No regime has two training periods with enough passengers')
    return memberships


def gradient_gap(gradient, environment):
    """Compute mean centered dispersion of componentwise gradient variances."""
    squared = gradient.square()
    variance_losses = []
    for weights in environment:
        average = weights @ gradient
        variance = weights @ squared - average.square()
        variance_losses.append((variance - variance.mean(0)).square().mean())
    return sum(variance_losses) / len(variance_losses)


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(OUT / 'design.npz') as packet:
        ids, y, group, reserved, folds, numeric, regime, period, tags = [packet[key] for key in
            ('ids', 'y', 'group', 'reserved', 'folds', 'features', 'regime', 'period', 'tags')]
    n = len(y)
    y = torch.tensor(y, dtype=torch.float32)

    class PassengerModel(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.representation = nn.Sequential(nn.Linear(width, 56), nn.LayerNorm(56), nn.SiLU(),
                                                nn.Linear(56, 28), nn.LayerNorm(28), nn.SiLU())
            self.classifier = nn.Linear(28, 1)

        def forward(self, x):
            latent = self.representation(x)
            return self.classifier(latent).flatten(), latent

    def update(model, optimizer, x, target, environment=None, weight=0.):
        scores, latent = model(x)
        objective = F.binary_cross_entropy_with_logits(scores, target)
        if environment is not None:
            residual = (scores.sigmoid() - target)[:, None]
            gradient = torch.cat((latent * residual, residual), dim=1)
            objective += weight * gradient_gap(gradient, environment)
        optimizer.zero_grad()
        objective.backward()
        optimizer.step()

    def evaluate(model, x, target, real, placebo):
        with torch.no_grad():
            scores, latent = model(x)
            residual = (scores.sigmoid() - target)[:, None]
            gradient = torch.cat((latent * residual, residual), dim=1)
            return dict(loss=float(F.binary_cross_entropy_with_logits(scores, target)),
                        real_gap=float(gradient_gap(gradient, real)), sham_gap=float(gradient_gap(gradient, placebo)))

    for i, (tag, fold) in enumerate(zip(tags, folds, strict=True)):
        probabilities = np.full((len(ids), len(MODEL_MODES)), np.nan)
        stats = []
        for k in range(5):
            train = np.flatnonzero(~reserved[:n] & (fold[:n] != k))
            query = np.flatnonzero(fold == k)
            assert not np.isin(group[train], group[query]).any()
            assert not reserved[train].any()
            torch.manual_seed(62143 + 19 * i + k)
            shams = permuted_periods(group[train], regime[train], period[train], 58823 + 47 * i + k)
            design = ((numeric - numeric[train].mean(0)) / numeric[train].std(0).clip(.12)).clip(-6., 6.)
            x, z = torch.tensor(design[train], dtype=torch.float32), torch.tensor(design[query], dtype=torch.float32)
            label = y[train]
            real, placebo = [tuple(torch.tensor(w) for w in environment_weights(regime[train], v))
                             for v in (period[train], shams)]
            assert [len(w) for w in real] == [len(w) for w in placebo]
            warm = PassengerModel(x.shape[1])
            optimizer = torch.optim.AdamW(warm.parameters(), lr=.007, weight_decay=.025)
            for _ in range(70):
                update(warm, optimizer, x, label)
            start = copy.deepcopy(warm.state_dict())
            arms = {}
            for j, (mode, environment) in enumerate(zip(MODEL_MODES, (None, placebo, real), strict=True)):
                warm.load_state_dict(start)
                optimizer = torch.optim.AdamW(warm.parameters(), lr=.0025, weight_decay=.025)
                snapshots = []
                for step in range(44):
                    update(warm, optimizer, x, label, environment, VARIANCE_WEIGHT * min(1., (step + 1) / 12.))
                    if step in (27, 35, 43):
                        with torch.no_grad():
                            snapshots.append(warm(z)[0].sigmoid().numpy())
                probabilities[query, j] = np.mean(snapshots, axis=0)
                arms[mode] = evaluate(warm, x, label, real, placebo)
            stats.append(dict(fold=k, train=len(train), query=len(query), shuffled=int((shams != period[train]).sum()),
                              environments=[len(w) for w in real], arms=arms))
        assert np.isfinite(probabilities).all()
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, probability=probabilities, fold=fold)
        (OUT / f'{tag}_fitting.json').write_text(json.dumps(stats) + '\n')
        print('Fitted', tag, flush=True)


def run():
    import pandas as pd

    from age_hazard_evidence_n29 import FEES, count
    from paired_view_interactions_n28 import matrices
    from rebuild_reserved_order_models_d02 import OUT as REBUILD, TAGS, fitting_plan
    from route_archived_corrections_on_later_bookings_d02 import OUT as HISTORY
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{part}.csv', usecols=lambda k: k != 'Name')
                       for part in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(y, frame.Transported.iloc[:n])
    frame = frame.drop(columns='Transported')
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    reserved = np.isin(group, group[:n][later]) | (np.arange(len(ids)) >= n)
    cabin = frame.Cabin.str.split('/', expand=True)
    lane = (cabin[0] + cabin[2]).fillna('?')
    phase = pd.to_numeric(cabin[1]).groupby(lane).rank(method='dense')
    phase = ((phase - .5) / phase.groupby(lane).transform('max')).to_numpy()
    folds = np.stack(fitting_plan(group, phase, reserved))
    with np.load(REBUILD / 'design.npz') as clean:
        expected = dict(ids=ids, y=y, group=group, reserved=reserved, folds=folds)
        for field, values in expected.items():
            np.testing.assert_array_equal(clean[field], values)
    positive = frame[FEES].gt(0).to_numpy()
    retail = positive[:, [1, 2]].any(1)
    personal = positive[:, [0, 3, 4]].any(1)
    awake_mixed = frame.CryoSleep.eq(False).to_numpy() & retail & personal
    sleep_no_positive = frame.CryoSleep.eq(True).to_numpy() & ~(retail | personal)
    regime = np.select((awake_mixed, sleep_no_positive), (0, 1), 2)
    period = group * 4 // (group.max() + 1)
    raw = np.column_stack((*matrices(frame), period / 3, group / group.max(), np.nan_to_num(phase, nan=-1.),
                           np.eye(len(REGIMES))[regime]))
    assert np.isfinite(raw).all()
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'design.npz', ids=ids, y=y, group=group, reserved=reserved, folds=folds,
                        features=raw, regime=regime, period=period, tags=TAGS)
    subprocess.run([str(ROOT / '.venv-neural/bin/python'), __file__, 'worker'], check=True)

    with np.load(HISTORY / 'actions.npz') as old:
        for field, value in (('ids', ids), ('y', y), ('parent', parent)):
            np.testing.assert_array_equal(old[field], value)
        uncovered = persistent[:n] & ~old['full'][:n].any(1)
    wrong = y != parent[:n]
    scopes = dict(known=known, common=known & common[:n], persistent=known & persistent[:n], later=later,
                  uncovered=known & uncovered, later_uncovered=later & uncovered,
                  awake_mixed=known & awake_mixed[:n], sleep_no_positive=known & sleep_no_positive[:n],
                  awake_mixed_uncovered=known & uncovered & awake_mixed[:n],
                  sleep_no_positive_uncovered=known & uncovered & sleep_no_positive[:n])
    assert (wrong & scopes['uncovered']).sum() == 482

    def measure(flag):
        return {name: count(flag[:n], scope, wrong) for name, scope in scopes.items()} | {'test': int(flag[n:].sum())}

    modes = MODEL_MODES + ('clean_tree_mean',) + tuple(f'blend_{mode}' for mode in MODEL_MODES)
    reports, actions = {}, []
    for tag, fold in zip(TAGS, folds, strict=True):
        with np.load(OUT / f'{tag}.npz') as packet:
            np.testing.assert_array_equal(packet['ids'], ids)
            np.testing.assert_array_equal(packet['fold'], fold)
            scores = packet['probability']
        with np.load(REBUILD / f'{tag}.npz') as clean:
            np.testing.assert_array_equal(clean['fold'], fold)
            trees = clean['sources'][:, :2].mean(1)
        full = np.column_stack((scores, trees, .5 * (scores + trees[:, None])))
        decisions = full >= .5
        flag = dict(zip(modes, (decisions != parent[:, None]).T, strict=True))
        flag['true_only'] = flag['true_period'] & ~flag['plain'] & ~flag['shuffled_period']
        flag['blend_true_only'] = flag['blend_true_period'] & ~flag['blend_plain'] & ~flag['blend_shuffled_period']
        actions.append(flag)
        eps = full[:n].clip(.00001, .99999)
        loss = -np.where(y[:, None], np.log(eps), np.log1p(-eps))
        score = decisions[:n] == y[:, None]
        improvement = {}
        for real, control in (('true_period', 'plain'), ('true_period', 'shuffled_period'),
                              ('blend_true_period', 'blend_plain'), ('blend_true_period', 'blend_shuffled_period')):
            a, b = modes.index(real), modes.index(control)
            delta = score[:, a].astype(int) - score[:, b].astype(int)
            improvement[f'{real}_over_{control}'] = {name: int(delta[s].sum()) for name, s in scopes.items()}
        reports[tag] = dict(correct=dict(zip(modes, score[known].sum(0).tolist(), strict=True)),
                            late_correct=dict(zip(modes, score[later].sum(0).tolist(), strict=True)),
                            late_log_loss=dict(zip(modes, loss[later].mean(0).tolist(), strict=True)),
                            moves={mode: measure(v) for mode, v in flag.items()}, improvements=improvement,
                            fitting=json.loads((OUT / f'{tag}_fitting.json').read_text()))
        np.savez_compressed(OUT / f'{tag}_full.npz', ids=ids, test_fold=fold, parent=parent, probability=full, modes=modes)
        print(tag, reports[tag]['correct'], reports[tag]['improvements'], flush=True)
    repeated = {mode: np.count_nonzero([flag[mode] for flag in actions], axis=0) >= 2 for mode in actions[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    measured = {mode: measure(v) for mode, v in repeated.items()}
    REPORT.write_text(json.dumps(dict(reference=59199611, paper=PAPER, compared=int(known.sum()),
        reference_correct=int((known & ~wrong).sum()), reference_later_correct=int((later & ~wrong).sum()),
        cohort_rows={mode: int(s.sum()) for mode, s in scopes.items()},
        cohort_errors={mode: int((s & wrong).sum()) for mode, s in scopes.items()},
        splits=reports, repeated=measured, variance_weight=VARIANCE_WEIGHT,
        method='Fit a full-roster neural classifier under random whole-booking, contiguous booking and contiguous berth '
               'holdouts. After shared warmup, the Fishr-style objective aligns componentwise variances of per-passenger '
               'logistic readout gradients across chronological eras within three fixed spending/sleep regimes. Compare '
               'with ordinary optimization and the same penalty applied to shuffled eras. Shuffle whole bookings within '
               'identical counts of the three regimes. All three arms see identical actual features. Evaluate a fixed '
               '50/50 blend with the mean of the two clean nested tree forecasts from rebuild_reserved_order_models_d02. '
               'No historical confidence enters any fit or blend. The actual scored parent and 28 archived action arrays '
               'enter only post-prediction comparisons. No later outcomes enter optimization or model selection. Previous '
               'experiments used aggregate comparisons on this historical late evaluation set.'), indent=2) + '\n')
    print('Repeated', {mode: {k: v[k] for k in ('known', 'later', 'uncovered', 'test')} for mode, v in measured.items()}, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['worker']:
        worker()
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            run()
