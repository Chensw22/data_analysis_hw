"""Train a full-roster correction with smooth accuracy constraints by observable cohort."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dec01_train_accuracy_with_cohort_constraints'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/train_accuracy_with_cohort_constraints_d01.json'
TAGS = ('accuracy-cohorts-52081', 'accuracy-cohorts-13499', 'contiguous')
MODES = ('log_loss', 'smooth_accuracy', 'shuffled_constraints', 'cohort_constraints')
REGIMES = ('solo_mixed_awake', 'solo_zero_sleep', 'other_solo', 'multi')
NAMES = tuple(f'{regime}_{side}' for regime in REGIMES for side in ('parent_false', 'parent_true'))


def shuffle_groups(cohort, margin, correct, seed):
    rng = np.random.default_rng(seed)
    # Retain exact group totals, direction, and the archived confidence bands.
    cell = 10 * (cohort % 2) + 2 * np.digitize(abs(margin), [.25, .6, 1.3, 2.3]) + correct
    shuffled = cohort.copy()
    for c in np.unique(cell):
        ix = np.flatnonzero(cell == c)
        shuffled[ix] = rng.permutation(cohort[ix])
    return shuffled


def worker():
    import copy

    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(OUT / 'design.npz') as packet:
        ids, y, raw, group, folds, early, prior, cohort = [packet[k] for k in
            ('ids', 'y', 'raw', 'group', 'folds', 'early', 'prior', 'cohort')]
    truth = torch.tensor(y, dtype=torch.float32)
    anchor = torch.tensor(prior, dtype=torch.float32)

    def smooth(logits, targets):
        return torch.sigmoid(-(2 * targets - 1) * logits / .40)

    for split, (tag, fold) in enumerate(zip(TAGS, folds, strict=True)):
        logits = np.full((len(ids), len(MODES)), np.nan)
        diagnostics = []
        for k in range(5):
            train = np.flatnonzero(early & (fold != k))
            query = np.flatnonzero(fold == k) if k < 4 else np.arange(len(y), len(ids))
            assert not np.isin(group[train], group[query]).any()
            feat = torch.tensor(((raw - raw[train].mean(0)) / raw[train].std(0).clip(.15)).clip(-6, 6), dtype=torch.float32)
            x, y_train, offset = feat[train], truth[train], anchor[train]
            old_error = smooth(offset, y_train)
            seed = 43627 + split * 17 + k
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.LayerNorm(64), nn.SiLU(),
                                  nn.Linear(64, 24), nn.SiLU(), nn.Linear(24, 1))
            nn.init.zeros_(model[-1].weight)
            nn.init.zeros_(model[-1].bias)
            warm = torch.optim.AdamW(model.parameters(), lr=.0017, weight_decay=.02)
            for _ in range(12):
                for rows in np.array_split(rng.permutation(len(x)), int(np.ceil(len(x) / 224))):
                    move = model(x[rows]).flatten()
                    value = F.binary_cross_entropy_with_logits(offset[rows] + move, y_train[rows])
                    warm.zero_grad()
                    (value + .02 * move.square().mean()).backward()
                    warm.step()
            initial = copy.deepcopy(model.state_dict())
            real = cohort[train]
            correct_mask = (offset >= 0) == y_train.bool()
            right = correct_mask.numpy()
            shuffled = shuffle_groups(real, prior[train], right, seed + 3)
            np.testing.assert_array_equal(np.bincount(real), np.bincount(shuffled))
            np.testing.assert_array_equal(np.bincount(real[right]), np.bincount(shuffled[right]))
            assert len(np.unique(real[right])) == len(NAMES)
            correct_at_start = correct_mask.float()[:, None]
            actual_design = F.one_hot(torch.as_tensor(real), num_classes=len(NAMES)).float() * correct_at_start
            actual_design /= actual_design.sum(0)
            fake_design = F.one_hot(torch.as_tensor(shuffled), num_classes=len(NAMES)).float() * correct_at_start
            fake_design /= fake_design.sum(0)
            objectives = []
            for mode in range(len(MODES)):
                model.load_state_dict(initial)
                optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.025)
                dual = torch.zeros(len(NAMES))
                normalized = fake_design if mode == 2 else actual_design
                snapshots = []
                for step in range(110):
                    move = model(x).flatten()
                    z = offset + move
                    likelihood = F.binary_cross_entropy_with_logits(z, y_train)
                    difference = smooth(z, y_train) - old_error
                    penalty = .02 * move.square().mean()
                    if mode == 0:
                        objective = likelihood + penalty
                    else:
                        violation = difference.relu() @ normalized - .015
                        objective = .35 * likelihood + .65 * difference.mean() + penalty + dual @ violation
                    optimizer.zero_grad()
                    objective.backward()
                    optimizer.step()
                    if mode >= 2:
                        dual = (dual + .35 * violation.detach()).clamp(0, 2)
                    if step in (64, 86, 109):
                        with torch.no_grad():
                            snapshots.append((anchor[query] + model(feat[query]).flatten()).numpy())
                logits[query, mode] = np.mean(snapshots, axis=0)
                with torch.no_grad():
                    last_delta = smooth(offset + model(x).flatten(), y_train) - old_error
                    objectives.append(dict(actual_harm=(last_delta.relu() @ actual_design).tolist(), multipliers=dual.tolist()))
            diagnostics.append(objectives)
        assert np.isfinite(logits).all()
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, logits=logits)
        (OUT / f'{tag}_training.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
        print(tag, flush=True)


def run():
    import pandas as pd

    from age_hazard_evidence_n29 import ART, FEES, count
    from blind_neural_kernel_benchmark_d01 import allocation
    from paired_view_interactions_n28 import matrices
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{s}.csv') for s in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    np.testing.assert_array_equal(frame.Transported.iloc[:n], y)
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    solo = ~frame.PassengerId.str[:4].duplicated(keep=False).to_numpy()
    early = known & ~np.isin(group[:n], group[:n][later])
    flags = frame[FEES].gt(0).to_numpy()
    mixed_awake = flags[:, [1, 2]].any(1) & flags[:, [0, 3, 4]].any(1) & frame.CryoSleep.eq(False).to_numpy()
    zero_sleep = ~flags.any(1) & frame.CryoSleep.eq(True).to_numpy()
    regime = np.select((solo & mixed_awake, solo & zero_sleep, solo), [0, 1, 2], default=3)
    cohorts = 2 * regime + parent
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as archive:
        np.testing.assert_array_equal(ids, archive['ids'])
        prior = np.where(parent, 1., -1.) * archive['conf'].clip(.0001, 7)
    raw = np.column_stack((*matrices(frame), prior / 4, regime == 0, regime == 1))
    folds = [group[:n] * 4 // (group.max() + 1) if tag == 'contiguous' else allocation(group[:n], tag, 4) for tag in TAGS]
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'design.npz', ids=ids, y=y, raw=raw, group=group, folds=np.stack(folds), early=early,
                        prior=prior, cohort=cohorts)
    subprocess.run([str(ROOT / '.venv-neural/bin/python'), __file__, 'worker'], check=True)
    wrong = y != parent[:n]
    scopes = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=later)
    groups = {v: known & (cohorts[:n] == j) for j, v in enumerate(NAMES)}
    assert [(wrong & common[:n] & groups[NAMES[j]]).sum() for j in (0, 1, 3)] == [295, 122, 233]

    def measure(v):
        return {k: count(v[:n], area, wrong) for k, area in scopes.items()} | {'test': int(v[n:].sum())}

    results, changes = {}, []
    for tag in TAGS:
        with np.load(OUT / f'{tag}.npz') as archive:
            np.testing.assert_array_equal(archive['ids'], ids)
            np.testing.assert_array_equal(archive['y'], y)
            p = archive['logits']
        log_loss, accuracy, shuffled, constrained = ((p >= 0) != parent[:, None]).T
        actions = dict(log_loss=log_loss, smooth=accuracy, shuffled=shuffled, constrained=constrained,
                       constrained_only=constrained & ~log_loss & ~accuracy & ~shuffled,
                       robust_only=constrained & shuffled & ~log_loss & ~accuracy)
        changes.append(actions)
        correct = ((p[:n][known] >= 0) == y[known, None]).sum(0)
        training = json.loads((OUT / f'{tag}_training.json').read_text())
        train_metrics = {}
        for j, mode in enumerate(MODES):
            harm = np.array([row[j]['actual_harm'] for row in training])
            active = np.array([row[j]['multipliers'] for row in training]) > 0
            train_metrics[mode] = dict(mean_smooth_harm=float(harm.mean()), active_end_groups=int(active.sum()))
        results[tag] = dict(correct=dict(zip(MODES, correct.tolist())),
                            actions={k: measure(v) for k, v in actions.items()},
                            constraints_by_cohort={k: count(constrained[:n], m, wrong) for k, m in groups.items()},
                            training=train_metrics)
        print(tag, results[tag]['correct'], results[tag]['actions']['constrained_only'], flush=True)
    repeated = {name: np.count_nonzero([a[name] for a in changes], axis=0) >= 2 for name in changes[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611, splits=results, repeated={k: measure(v) for k, v in repeated.items()},
        method='Warm-start the same full-roster correction network for all modes. Compare continued log-loss '
               'fitting, smooth per-person classification error, and soft constraints on the average '
               'increase in smooth error among initially correct passengers in each cohort. Shuffled groups '
               'retain exact counts by confidence band, correctness, and decision direction. '
               'Later bookings are excluded from all training and the held order predictions are assessed '
               'against actual discrete accuracy.'), indent=2) + '\n')
    print({k: measure(v) for k, v in repeated.items()}, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['worker']:
        worker()
    else:
        run()
