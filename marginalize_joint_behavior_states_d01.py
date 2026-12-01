"""Train a joint sleep and receipt classifier with partially observed states."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dec01_marginalize_joint_behavior_states'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/marginalize_joint_behavior_states_d01.json'
TAGS = ('behavior-states-49993', 'behavior-states-34121', 'contiguous')
MODES = ('direct', 'independent', 'joint_coarsened', 'joint_marginalized')
STATES = ((np.arange(8)[:, None] >> np.arange(3)) & 1).astype(bool)


def compatibility(observed, uncertain):
    return ((observed[:, None, :] == STATES[None, :, :]) | uncertain[:, None, :]).all(2)


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(OUT / 'design.npz') as packet:
        ids, y, context, extra, mask, prior, groups, folds, early = [packet[k] for k in
            ('ids', 'y', 'context', 'extra', 'mask', 'prior', 'groups', 'folds', 'early')]
    allowed = torch.tensor(mask, dtype=torch.bool)
    canonical = F.one_hot(allowed.int().argmax(1), num_classes=8).bool()
    state_bits = torch.tensor(STATES, dtype=torch.float32)
    target = torch.tensor(y, dtype=torch.float32)
    offset = torch.tensor(prior, dtype=torch.float32)

    class BehaviorNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.register = nn.Sequential(nn.Linear(context.shape[1], 40), nn.LayerNorm(40), nn.SiLU(),
                                          nn.Linear(40, 24), nn.SiLU())
            self.state = nn.Linear(24, 8)
            self.bits = nn.Linear(24, 3)
            self.classify = nn.Sequential(nn.Linear(24 + extra.shape[1], 32), nn.SiLU(), nn.Linear(32, 8))
            nn.init.zeros_(self.classify[-1].weight)
            nn.init.zeros_(self.classify[-1].bias)

        def forward(self, registered, numeric, offsets, allowed_states, mode):
            h = self.register(registered)
            increments = self.classify(torch.column_stack((h, numeric)))
            if mode == 0:
                adjustment = increments[:, 0]
                return torch.sigmoid(offsets + adjustment), 0., adjustment.square().mean()
            log_mass = (self.bits(h) @ state_bits.T) if mode == 1 else self.state(h)
            log_mass = log_mass.log_softmax(1)
            support = log_mass.masked_fill(~allowed_states, -torch.inf)
            evidence = support.logsumexp(1)
            posterior = (support - evidence[:, None]).exp()
            score = (posterior * (offsets[:, None] + increments).sigmoid()).sum(1)
            return score, -evidence.mean(), increments.square().mean()

    for i, (tag, fold) in enumerate(zip(TAGS, folds, strict=True)):
        probabilities = np.full((len(ids), len(MODES)), np.nan)
        for k in range(5):
            train = np.flatnonzero(early & (fold != k))
            query = np.flatnonzero(fold == k) if k < 4 else np.arange(len(y), len(ids))
            assert not np.isin(groups[train], groups[query]).any()
            def scaled(x):
                return torch.tensor(((x - x[train].mean(0)) / x[train].std(0).clip(.15)).clip(-6, 6), dtype=torch.float32)
            fields, info = scaled(context), scaled(extra)
            for j, mode in enumerate(MODES):
                seed = 82721 + 23 * i + k
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                model = BehaviorNet()
                batches = int(np.ceil(len(train) / 192))
                optimizer = torch.optim.AdamW(model.parameters(), lr=.0014, weight_decay=.018)
                results = []
                for epoch in range(22):
                    for rows in np.array_split(rng.permutation(train), batches):
                        fit_mask = canonical[rows] if mode == 'joint_coarsened' else allowed[rows]
                        p, nll, penalty = model(fields[rows], info[rows], offset[rows], fit_mask, j)
                        loss = F.binary_cross_entropy(p.clamp(1.e-5, 1 - 1.e-5), target[rows]) + .18 * nll + .02 * penalty
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    if epoch in (11, 16, 21):
                        with torch.no_grad():
                            test_mask = canonical[query] if mode == 'joint_coarsened' else allowed[query]
                            pred, _, _ = model(fields[query], info[query], offset[query], test_mask, j)
                            results.append(pred.numpy())
                probabilities[query, j] = np.mean(results, axis=0)
        assert np.isfinite(probabilities).all()
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, p=probabilities)
        print(tag, flush=True)


def run():
    import pandas as pd

    from age_hazard_evidence_n29 import ART, FEES, count
    from blind_neural_kernel_benchmark_d01 import allocation
    from orthogonalize_sleep_and_spending_d01 import designs
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, late, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{name}.csv') for name in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(frame.Transported.iloc[:n], y)
    groups = frame.PassengerId.str[:4].astype(int).to_numpy()
    solo = ~frame.PassengerId.str[:4].duplicated(keep=False).to_numpy()
    early = ~np.isin(groups[:n], groups[:n][late])
    fields, b, _, awake_mixed, sleep_zero = designs(frame)
    raw_fees = frame[FEES]
    retail, personal = raw_fees.iloc[:, [1, 2]], raw_fees.iloc[:, [0, 3, 4]]
    paid = [f.gt(0).any(axis=1).to_numpy() for f in (retail, personal)]
    observed = np.column_stack((frame.CryoSleep.eq(True), *paid))
    uncertain = np.column_stack((frame.CryoSleep.isna(), *(
        f.isna().any(axis=1).to_numpy() & ~marked for f, marked in zip((retail, personal), paid, strict=True))))
    mask = compatibility(observed, uncertain)
    np.testing.assert_array_equal(mask.sum(1), 1 << uncertain.sum(1))
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as packet:
        np.testing.assert_array_equal(packet['ids'], ids)
        prior = np.where(parent, 1., -1.) * packet['conf'].clip(.0001, 7.)
    folds = [groups[:n] * 4 // (groups.max() + 1) if tag == 'contiguous' else allocation(groups[:n], tag, 4) for tag in TAGS]
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'design.npz', ids=ids, y=y, context=fields, extra=np.column_stack((b, prior / 4)),
                        mask=mask, prior=prior, groups=groups, early=early, folds=np.stack(folds))
    subprocess.run([str(ROOT / '.venv-neural/bin/python'), __file__, 'worker'], check=True)
    wrong = y != parent[:n]
    scopes = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=late,
                  solo_awake_mixed=known & solo[:n] & awake_mixed[:n],
                  solo_sleep_zero=known & solo[:n] & sleep_zero[:n], partial=known & (mask[:n].sum(1) > 1))

    def measure(a):
        return {k: count(a[:n], m, wrong) for k, m in scopes.items()} | {'test': int(a[n:].sum())}

    results, changes = {}, []
    for tag in TAGS:
        with np.load(OUT / f'{tag}.npz') as packet:
            np.testing.assert_array_equal(packet['ids'], ids)
            np.testing.assert_array_equal(packet['y'], y)
            p = packet['p']
        direct, independent, crudely, joint = ((p >= .5) != parent[:, None]).T
        rules = dict(direct=direct, joint=joint, joint_only=joint & ~direct & ~independent & ~crudely,
                     joint_either=joint & crudely & ~direct & ~independent,
                     partial_only=joint & ~crudely & ~direct & (mask.sum(1) > 1))
        results[tag] = dict(actions={k: measure(v) for k, v in rules.items()},
                            correct=dict(zip(MODES, ((p[:n][known] >= .5) == y[known, None]).sum(0).tolist())))
        changes.append(rules)
        print(tag, results[tag]['correct'], results[tag]['actions']['joint_only'], flush=True)
    repeated = {name: np.count_nonzero([v[name] for v in changes], axis=0) >= 2 for name in changes[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611, splits=results, repeated={k: measure(v) for k, v in repeated.items()},
        method='Predict three latent bits for sleep and the two service families, and evaluate the joint '
               'likelihood of a compatible subset of the eight states. The outcome head adds a regularized '
               'correction to the same archived margin in all arms. Compare direct binary classification, '
               'factorized prior states, and joint states with deterministic missing-state assignments or '
               'exact marginalization. Earlier booking training excludes all reserved later labels. '
               'Test fits vary the neural initialization and order of the shared early training pool.'), indent=2) + '\n')
    print({k: measure(v) for k, v in repeated.items()}, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['worker']:
        worker()
    else:
        run()
