"""Separate receipt occurrence, amount, and dependence with partial observations."""
import json
import subprocess
import sys
from math import log, pi

import numpy as np

from score_joint_manifest_blocks_d02 import BLOCKS, OUT as RAW, ROOT, TAGS, forward_basis

OUT = ROOT / 'artifacts/dec02_fit_joint_hurdle_with_partial_amounts'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/fit_joint_hurdle_with_partial_amounts_d02.json'
MODES = ('forward', 'occurrence', 'diagonal_amount', 'correlated_amount', 'reversed_correlation')
STATES = ((np.arange(32)[:, None] >> np.arange(5)) & 1).astype(bool)
DF = 6.


def compatible(paid, missing):
    return ((paid[:, None] == STATES[None]) | missing[:, None]).all(2)


def multivariate_t(value, center, variance, factors, mask, mode):
    import torch

    residual = ((value - center) * mask).unsqueeze(2)
    extra = factors.square().sum(2)
    d = mask.sum(1)
    if mode == 'diagonal':
        v = torch.where(mask, variance + extra, 1.)
        log_det = v.log().sum(1)
        quadratic = (residual.squeeze(2).square() / v).sum(1)
    else:
        if mode == 'reversed':
            sign = torch.as_tensor([1., -1., 1., -1., 1.], dtype=value.dtype)
            factors = factors * sign[None, :, None]
        masked = factors * mask.unsqueeze(2)
        cov = torch.diag_embed(torch.where(mask, variance, 1.)) + masked @ masked.mT
        chol = torch.linalg.cholesky(cov)
        log_det = 2 * torch.diagonal(chol, dim1=1, dim2=2).log().sum(1)
        quadratic = torch.linalg.solve_triangular(chol, residual, upper=False).square().sum((1, 2))
    size = (DF + d) / 2
    constant = size.lgamma() - torch.lgamma(torch.as_tensor(DF / 2, dtype=value.dtype)) - .5 * d * log(DF * pi)
    return constant - .5 * log_det - size * torch.log1p(quadratic / DF)


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(OUT / 'design.npz') as z:
        ids, y, group, folds, inner, early, context, values = [z[k] for k in
            ('ids', 'y', 'group', 'folds', 'inner', 'early', 'context', 'values')]
    n = len(y)
    missing = ~np.isfinite(values)
    positive = values > 0
    log_value = np.log1p(np.where(positive, values, 0))
    known = torch.tensor(~missing)
    obs = torch.tensor(positive)
    usage = torch.tensor(compatible(positive, missing))
    truth = torch.tensor(y, dtype=torch.float32)
    seen = torch.tensor(missing, dtype=torch.float32)

    class Hurdle(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.core = nn.Sequential(nn.Linear(width + 6, 44), nn.LayerNorm(44), nn.SiLU(),
                                      nn.Linear(44, 26), nn.SiLU())
            self.usage = nn.Linear(26, 37)
            self.sizes = nn.Sequential(nn.Linear(31, 30), nn.SiLU(), nn.Linear(30, 20))

        def forward(self, x, target_rows, label, value, evaluation):
            mark = obs[target_rows]
            x = self.core(torch.column_stack((x, label, seen[target_rows])))
            binary, joint = self.usage(x).split([5, 32], 1)
            direct = -F.binary_cross_entropy_with_logits(binary, mark.to(x.dtype), reduction='none')
            independent = (direct * known[target_rows]).sum(1)
            exact = joint.log_softmax(1).masked_fill(~usage[target_rows], -torch.inf).logsumexp(1)
            mean, raw_scale, raw_rank = self.sizes(torch.column_stack((x, mark))).split([5, 5, 10], 1)
            scale = (.22 + 1.9 * raw_scale.sigmoid()).square()
            rank = .85 * raw_rank.reshape(len(x), 5, 2).tanh()
            full = multivariate_t(value[target_rows], mean, scale, rank, mark, 'full')
            if evaluation:
                diagonal = multivariate_t(value[target_rows], mean, scale, rank, mark, 'diagonal')
                flipped = multivariate_t(value[target_rows], mean, scale, rank, mark, 'reversed')
                return torch.column_stack((independent, exact, diagonal, full, flipped))
            return independent, exact, full

    def fit(bank, query, seed):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        cent = np.array([log_value[bank, i][positive[bank, i]].mean() for i in range(5)])
        width = np.array([log_value[bank, i][positive[bank, i]].std() for i in range(5)]).clip(.25)
        scaled = torch.tensor(np.where(positive, (log_value - cent) / width, 0), dtype=torch.float32)
        fields = torch.tensor(((context - context[bank].mean(0)) / context[bank].std(0).clip(.15)).clip(-5, 5), dtype=torch.float32)
        model = Hurdle(context.shape[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=.022)
        for _ in range(19):
            for rows in np.array_split(rng.permutation(bank), int(np.ceil(len(bank) / 210))):
                independent, exact, full = model(fields[rows], rows, truth[rows], scaled, False)
                loss = -(exact + .4 * independent + full).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            p0, p1 = [model(fields[query], query, torch.full((len(query),), c), scaled, True) for c in (0., 1.)]
        evidence = (p1 - p0).numpy()
        np.testing.assert_allclose(evidence[~positive[query].any(1), 2:], 0., atol=1.e-7)
        np.testing.assert_allclose(evidence[positive[query].sum(1) <= 1, 2:3],
                                   evidence[positive[query].sum(1) <= 1, 3:4], atol=2.e-5)
        return evidence.clip(-6, 6)

    for i, (tag, fold) in enumerate(zip(TAGS, folds, strict=True)):
        for k in range(5):
            train = np.flatnonzero(early & (fold != k))
            query = np.flatnonzero(fold == k) if k < 4 else np.arange(n, len(ids))
            evidence = np.full((len(train), 5), np.nan)
            future = []
            for j in range(3):
                chosen = inner[i, train] == j
                bank, val = train[~chosen], train[chosen]
                assert not np.isin(group[bank], group[np.r_[val, query]]).any()
                scores = fit(bank, np.r_[val, query], 95801 + 19 * i + 5 * k + j)
                evidence[chosen] = scores[:len(val)]
                future.append(scores[len(val):])
            assert np.isfinite(evidence).all()
            np.savez_compressed(OUT / f'{tag}_{k}.npz', t=train, q=query, ids=ids[query], labels=y[train],
                                training=evidence, query=np.mean(future, axis=0))
            print(tag, k, flush=True)


def run():
    import pandas as pd
    from sklearn.linear_model import LogisticRegression

    from age_hazard_evidence_n29 import ART, FEES, count
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    roster = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{a}.csv', usecols=['PassengerId', *FEES])
                        for a in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(roster.PassengerId, ids)
    values = roster[FEES].to_numpy(float)
    positive = values > 0
    mixed = positive[:, [1, 2]].any(1) & positive[:, [0, 3, 4]].any(1)
    complete = np.isfinite(values).all(1)
    with np.load(RAW / 'design.npz') as old:
        np.testing.assert_array_equal(old['ids'], ids)
        np.testing.assert_array_equal(old['y'], y)
        group, folds, inner, early = [old[k] for k in ('group', 'folds', 'inner', 'early')]
        x = [old['x_' + b] for b in BLOCKS]
        booking = old['context']
    assert not np.isin(group[:n][early], group[:n][later]).any()
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as p:
        np.testing.assert_array_equal(p['ids'], ids)
        prior = np.where(parent, 1., -1.) * p['conf'].clip(.0001, 7)
    raw = np.column_stack((*x, booking))
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'design.npz', ids=ids, y=y, group=group, folds=folds, inner=inner, early=early,
                        context=np.column_stack((x[0], x[2], booking)), values=values)
    subprocess.run([str(ROOT / '.venv-neural/bin/python'), __file__, 'worker'], check=True)
    wrong = y != parent[:n]
    scope = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=later,
                 mixed=known & mixed[:n], complete_mixed=known & mixed[:n] & complete[:n], missing=known & ~complete[:n])

    def measure(v):
        return {k: count(v[:n], m, wrong) for k, m in scope.items()} | {'test': int(v[n:].sum())}

    results, policies = {}, []
    for i, tag in enumerate(TAGS):
        scores = np.full((len(ids), len(MODES)), np.nan)
        for k in range(5):
            t = np.flatnonzero(early & (folds[i] != k))
            q = np.flatnonzero(folds[i] == k) if k < 4 else np.arange(n, len(ids))
            with np.load(OUT / f'{tag}_{k}.npz') as p:
                for key, value in (('t', t), ('q', q), ('ids', ids[q]), ('labels', y[t])):
                    np.testing.assert_array_equal(p[key], value)
                evidence = np.vstack((p['training'], p['query']))
            base = forward_basis(raw, y, prior, inner[i], t, q)
            ind, usage, diagonal, joint, reversed_ = evidence.T
            occurrence = np.column_stack((base, ind, usage - ind))
            continuous = np.column_stack((occurrence, diagonal))
            designs = (base, occurrence, continuous, np.c_[continuous, joint - diagonal], np.c_[continuous, reversed_ - diagonal])
            for j, design in enumerate(designs):
                readout = LogisticRegression(C=.28, max_iter=450).fit(design[:len(t)], y[t])
                scores[q, j] = readout.predict_proba(design[len(t):])[:, 1]
        assert np.isfinite(scores).all()
        direct, occ, diag, joint, sham = ((scores >= .5) != parent[:, None]).T
        changes = dict(forward=direct, occurrence=occ, amount=diag, joint=joint,
                       only_amount=diag & joint & ~occ & ~direct,
                       only_dependence=joint & ~diag & ~occ & ~direct & ~sham)
        policies.append(changes)
        results[tag] = dict(correct=dict(zip(MODES, ((scores[:n][known] >= .5) == y[known, None]).sum(0).tolist())),
                            actions={k: measure(a) for k, a in changes.items()})
        np.savez_compressed(OUT / f'{tag}_results.npz', ids=ids, y=y, parent=parent, scores=scores, **changes)
        print(tag, results[tag]['correct'], results[tag]['actions']['only_dependence'], flush=True)
    repeated = {k: np.count_nonzero([a[k] for a in policies], axis=0) >= 2 for k in policies[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611, splits=results, repeated={k: measure(a) for k, a in repeated.items()},
        method='Sum the probabilities of all 32 positive-charge patterns consistent with recorded zero/positive '
               'states and missing cells. For observed positive log amounts, use a conditional multivariate '
               'Student distribution with two low-rank dependence terms. The diagonal and sign-reversed '
               'covariance controls preserve the marginal scales and degrees of freedom. Fit the risk '
               'readout on fully cross-fitted scores on other bookings, with archived margin shared across '
               'variants. No reserved later label enters training.'), indent=2) + '\n')
    print({k: measure(a) for k, a in repeated.items()}, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['worker']:
        worker()
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            run()
