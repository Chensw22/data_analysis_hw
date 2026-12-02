"""Score every observed manifest tuple with conditional mixtures of finite marginals."""
import json
import subprocess
import sys

import numpy as np

from score_joint_manifest_blocks_d02 import BLOCKS, OUT as PREVIOUS, ROOT, TAGS, codebook, crossed_donors, fit_readout

OUT = ROOT / 'artifacts/dec02_score_full_tuple_mixtures'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/score_full_tuple_mixtures_d02.json'
MODES = ('raw', 'product', 'full_tuple_mixture', 'swapped_tuple')
COMPONENTS = 5


def worker():
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(PREVIOUS / 'design.npz') as z:
        ids, y, groups, folds, inner, early, context = [z[k] for k in
            ('ids', 'y', 'group', 'folds', 'inner', 'early', 'context')]
        parts = [z['x_' + k] for k in BLOCKS]
        targets = [z['marks_' + k] for k in BLOCKS]
        control_blocks = [z['cells_' + k] for k in BLOCKS]
    series = [np.column_stack((context, *[x for i, x in enumerate(parts) if i != j])) for j in range(len(BLOCKS))]
    truth = torch.as_tensor(y.astype('float32'))
    actual = [torch.tensor(a) for a in targets]
    n = len(y)

    class Mixture(nn.Module):
        def __init__(self, width, levels):
            super().__init__()
            self.levels = levels
            self.shared = nn.Sequential(nn.Linear(width + 1, 44), nn.LayerNorm(44), nn.SiLU(),
                                        nn.Linear(44, 26), nn.SiLU())
            self.product = nn.Linear(26, sum(levels))
            self.states = nn.Linear(26, COMPONENTS * sum(levels))
            self.weights = nn.Linear(26, COMPONENTS)

        def forward(self, x, hypothesis):
            h = self.shared(torch.column_stack((x, hypothesis)))
            independent = self.product(h).split(self.levels, 1)
            parts = self.states(h).reshape(len(h), COMPONENTS, sum(self.levels)).split(self.levels, 2)
            weights = self.weights(h).log_softmax(1)
            return independent, parts, weights

    def log_probability(estimated, marks):
        independent, parts, weights = estimated
        row = torch.arange(len(marks))
        marginal = sum(a.log_softmax(1)[row, marks[:, i]] for i, a in enumerate(independent))
        component = sum(a.log_softmax(2)[row, :, marks[:, i]] for i, a in enumerate(parts))
        joint = (weights + component).logsumexp(1)
        return marginal, joint

    def fit(train, query, seed):
        result = np.empty((len(query), len(BLOCKS), 3))
        for j, x in enumerate(series):
            chosen = crossed_donors(control_blocks[j], groups, train, query, np.random.default_rng(seed + j))
            values = torch.tensor(((x - x[train].mean(0)) / x[train].std(0).clip(.15)).clip(-6, 6), dtype=torch.float32)
            cardinalities = tuple(int(v) for v in targets[j].max(0) + 1)
            torch.manual_seed(seed + j)
            rng = np.random.default_rng(seed + j)
            model = Mixture(x.shape[1], cardinalities)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=.022)
            for _ in range(16):
                for batch in np.array_split(rng.permutation(train), int(np.ceil(len(train) / 240))):
                    independent, joint = log_probability(model(values[batch], truth[batch]), actual[j][batch])
                    loss = -.5 * (independent + joint).mean() / len(cardinalities)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            scores = []
            with torch.no_grad():
                for h in (0., 1.):
                    heads = model(values[query], torch.full((len(query),), h))
                    independent, joint = log_probability(heads, actual[j][query])
                    _, placebo = log_probability(heads, actual[j][chosen])
                    assert torch.all(independent <= 0) and torch.all(joint <= 1.e-6)
                    scores.append(torch.column_stack((independent, joint, placebo)).numpy())
            result[:, j] = np.clip(scores[1] - scores[0], -6, 6)
        return result

    for i, (tag, fold) in enumerate(zip(TAGS, folds, strict=True)):
        for k in range(5):
            t = np.flatnonzero(early & (fold != k))
            q = np.flatnonzero(fold == k) if k < 4 else np.arange(n, len(ids))
            evidence = np.full((len(t), len(BLOCKS), 3), np.nan)
            query = []
            for l in range(3):
                mask = inner[i, t] == l
                fit_rows, calibration = t[~mask], t[mask]
                assert not np.isin(groups[fit_rows], groups[np.r_[calibration, q]]).any()
                p = fit(fit_rows, np.r_[calibration, q], 78059 + 17 * i + 3 * k + l)
                evidence[mask] = p[:len(calibration)]
                query.append(p[len(calibration):])
            assert np.isfinite(evidence).all()
            np.savez_compressed(OUT / f'{tag}_{k}.npz', t=t, q=q, ids=ids[q], labels=y[t],
                                train=evidence, test=np.mean(query, axis=0))
            print(tag, k, flush=True)


def run():
    from age_hazard_evidence_n29 import ART, count
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    with np.load(PREVIOUS / 'design.npz') as packets:
        np.testing.assert_array_equal(ids, packets['ids'])
        np.testing.assert_array_equal(y, packets['y'])
        folds, group, inner, early = [packets[k] for k in ('folds', 'group', 'inner', 'early')]
        raw = np.column_stack([*[packets['x_' + name] for name in BLOCKS], packets['context']])
        receipts = packets['marks_receipt']
    assert not np.isin(group[:n][early], group[:n][later]).any()
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as z:
        np.testing.assert_array_equal(ids, z['ids'])
        signed_prior = np.where(parent, 1., -1.) * z['conf'].clip(.0001, 7)
    OUT.mkdir(exist_ok=True)
    subprocess.run([str(ROOT / '.venv-neural/bin/python'), __file__, 'worker'], check=True)
    vocab, states = codebook(receipts, np.flatnonzero(early))
    paid = receipts >= 2
    mixed = paid[:, [1, 2]].any(1) & paid[:, [0, 3, 4]].any(1)
    tail = states == len(vocab)
    wrong = y != parent[:n]
    masks = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=later,
                 mixed=known & mixed[:n], mixed_tail=known & mixed[:n] & tail[:n])

    def measure(v):
        return {k: count(v[:n], m, wrong) for k, m in masks.items()} | {'test': int(v[n:].sum())}

    reports, choices = {}, []
    for i, tag in enumerate(TAGS):
        scores = np.full((len(ids), len(MODES)), np.nan)
        for k in range(5):
            t = np.flatnonzero(early & (folds[i] != k))
            q = np.flatnonzero(folds[i] == k) if k < 4 else np.arange(n, len(ids))
            with np.load(OUT / f'{tag}_{k}.npz') as packet:
                for key, value in (('t', t), ('q', q), ('ids', ids[q]), ('labels', y[t])):
                    np.testing.assert_array_equal(packet[key], value)
                scores[q] = fit_readout(raw, y, signed_prior, inner[i], t, q, packet['train'], packet['test'])
        assert np.isfinite(scores).all()
        with np.load(PREVIOUS / f'{tag}_results.npz') as ref:
            np.testing.assert_array_equal(ref['ids'], ids)
            np.testing.assert_allclose(ref['p'][:, 0], scores[:, 0], atol=1.e-10, rtol=0)
            old = ref['p'][:, 2] >= .5
        direct, product, mixture, placebo = ((scores >= .5) != parent[:, None]).T
        flags = dict(direct=direct, product=product, mixture=mixture, placebo=placebo,
                     distinct=mixture & ~direct & ~product & ~placebo,
                     previously_pooled=mixture & ~direct & ~product & ~placebo & tail & mixed & (old == parent))
        choices.append(flags)
        reports[tag] = dict(correct=dict(zip(MODES, ((scores[:n][known] >= .5) == y[known, None]).sum(0).tolist())),
                            actions={k: measure(v) for k, v in flags.items()})
        np.savez_compressed(OUT / f'{tag}_results.npz', ids=ids, y=y, parent=parent, scores=scores, **flags)
        print(tag, reports[tag]['correct'], reports[tag]['actions']['distinct'], flush=True)
    repeated = {k: np.count_nonzero([a[k] for a in choices], axis=0) >= 2 for k in choices[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611, splits=reports, repeated={k: measure(v) for k, v in repeated.items()},
        mixed_test_in_old_tail=int((tail[n:] & mixed[n:]).sum()), mixed_test_count=int(mixed[n:].sum()),
        method='Five conditional mixture components each predict a product of fields. Sum their likelihoods '
               'for each exact ordinal tuple without collapsing rare combinations. Train with the same '
               'outer and inner whole-booking partitions, field semantics and forward calibration used '
               'by the coarsened block experiment. Keep an independent-product head in the same network. '
               'Compare with the independent head and crossed blocks from different bookings. Evaluate '
               'late reserved outcomes only after prediction.'), indent=2) + '\n')
    print({k: measure(v) for k, v in repeated.items()}, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['worker']:
        worker()
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            run()
