"""Compare outcome hypotheses using conditional probabilities of whole manifest blocks."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dec02_score_joint_manifest_blocks'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/score_joint_manifest_blocks_d02.json'
TAGS = ('whole-block-39269', 'whole-block-76367', 'contiguous')
MODES = ('raw', 'independent_marks', 'joint_blocks', 'swapped_blocks')
BLOCKS = ('registration', 'receipt', 'berth')


def codebook(target, training):
    observed, hist = np.unique(target[training], axis=0, return_counts=True)
    vocabulary = observed[np.argsort(-hist, kind='stable')[:32]]
    lookup = {tuple(v): i for i, v in enumerate(vocabulary)}
    classes = np.asarray([lookup.get(tuple(v), len(vocabulary)) for v in target])
    return vocabulary, classes


def crossed_donors(cells, group, train, query, rng):
    donors = np.empty(len(query), int)
    for c in np.unique(cells[query]):
        ask = np.flatnonzero(cells[query] == c)
        pool = train[cells[train] == c]
        if len(pool) < 4:
            # Coarse block signature is the high part of the code.
            pool = train[cells[train] // 10 == c // 10]
        if len(pool) == 0:
            donors[ask] = query[ask]
        else:
            donors[ask] = rng.choice(pool, len(ask), replace=True)
    real = donors != query
    assert not np.any(group[donors[real]] == group[query[real]])
    return donors


def forward_basis(raw, y, signed_prior, split, train, query):
    from nested_consensus_error_students_n30 import boost

    native, query_models = np.full(len(train), np.nan), []
    for g in range(3):
        selected = split[train] == g
        t, h = train[~selected], train[selected]
        model = boost().fit(raw[t], y[t])
        native[selected] = model.predict(raw[h], raw_score=True)
        query_models.append(model.predict(raw[query], raw_score=True))
    return np.column_stack((np.r_[native, np.mean(query_models, axis=0)], signed_prior[np.r_[train, query]]))


def fit_readout(raw, y, signed_prior, split, train, query, train_evidence, query_evidence):
    from sklearn.linear_model import LogisticRegression

    base = forward_basis(raw, y, signed_prior, split, train, query)
    independent, joint, placebo = np.moveaxis(np.concatenate((train_evidence, query_evidence)), 2, 0)
    designs = (base, np.c_[base, independent], np.c_[base, independent, joint - independent],
               np.c_[base, independent, placebo - independent])
    scores = []
    for x in designs:
        model = LogisticRegression(C=.28, max_iter=450).fit(x[:len(train)], y[train])
        scores.append(model.predict_proba(x[len(train):])[:, 1])
    return np.column_stack(scores)


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(OUT / 'design.npz') as z:
        ids, y, groups, folds, inner, early, context = [z[k] for k in
            ('ids', 'y', 'group', 'folds', 'inner', 'early', 'context')]
        parts = [z['x_' + k] for k in BLOCKS]
        target_blocks = [z['marks_' + k] for k in BLOCKS]
        control_blocks = [z['cells_' + k] for k in BLOCKS]
    series = [np.column_stack((context, *[a for i, a in enumerate(parts) if i != j])) for j in range(len(BLOCKS))]
    n = len(y)
    truth = torch.as_tensor(y.astype('float32'))
    target = [torch.tensor(a) for a in target_blocks]

    class Decoder(nn.Module):
        def __init__(self, width, levels, joint):
            super().__init__()
            self.widths = levels
            self.trunk = nn.Sequential(nn.Linear(width + 1, 48), nn.LayerNorm(48), nn.SiLU(),
                                       nn.Linear(48, 26), nn.SiLU())
            self.fields = nn.Linear(26, sum(levels))
            self.whole = nn.Linear(26, joint)

        def forward(self, x, y_value):
            h = self.trunk(torch.column_stack((x, y_value)))
            return self.fields(h).split(self.widths, dim=1), self.whole(h)

    def likelihood(fields, whole, vocab):
        mass = torch.zeros((len(whole), len(vocab)), dtype=whole.dtype)
        for i, col in enumerate(fields):
            mass += col.log_softmax(1)[:, vocab[:, i]]
        tail = (1 - mass.exp().sum(1)).clamp_min(1.e-8).log()
        return torch.column_stack((mass, tail)), whole.log_softmax(1)

    def fit_decoders(train, query, seed):
        arr = np.empty((len(query), len(BLOCKS), 3))
        counts = []
        for j, x in enumerate(series):
            raw = target_blocks[j]
            vocab, labels = codebook(raw, train)
            crossed = crossed_donors(control_blocks[j], groups, train, query, np.random.default_rng(seed + j))
            tor = torch.tensor(((x - x[train].mean(0)) / x[train].std(0).clip(.15)).clip(-5, 5), dtype=torch.float32)
            vocab_tensor = torch.tensor(vocab)
            ids_tensor = torch.tensor(labels)
            levels = tuple(int(v) for v in raw.max(0) + 1)
            torch.manual_seed(seed + j)
            rng = np.random.default_rng(seed + j)
            model = Decoder(x.shape[1], levels, len(vocab) + 1)
            opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.025)
            for _ in range(16):
                for batch in np.array_split(rng.permutation(train), int(np.ceil(len(train) / 224))):
                    fields, whole = model(tor[batch], truth[batch])
                    marginal = sum(F.cross_entropy(f, target[j][batch, i]) for i, f in enumerate(fields)) / len(fields)
                    loss = F.cross_entropy(whole, ids_tensor[batch]) + marginal
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            p = []
            with torch.no_grad():
                for hypothesis in (0., 1.):
                    fields, whole = model(tor[query], torch.full((len(query),), hypothesis))
                    marginal, joint = likelihood(fields, whole, vocab_tensor)
                    row = torch.arange(len(query))
                    p.append(torch.column_stack((marginal[row, ids_tensor[query]], joint[row, ids_tensor[query]],
                                                joint[row, ids_tensor[crossed]])).numpy())
            arr[:, j] = np.clip(p[1] - p[0], -6, 6)
            counts.append([len(vocab), int((labels[query] == len(vocab)).sum()), int((crossed != query).sum())])
        return arr, counts

    for j, (tag, fold) in enumerate(zip(TAGS, folds, strict=True)):
        for k in range(5):
            t = np.flatnonzero(early & (fold != k))
            q = np.flatnonzero(fold == k) if k < 4 else np.arange(n, len(ids))
            assert not np.isin(groups[t], groups[q]).any()
            training = np.full((len(t), len(BLOCKS), 3), np.nan)
            deployment = []
            counts = []
            for l in range(3):
                bank, validation = t[inner[j, t] != l], t[inner[j, t] == l]
                joined = np.r_[validation, q]
                assert not np.isin(groups[bank], groups[joined]).any()
                scores, support = fit_decoders(bank, joined, 60213 + 17 * j + 3 * k + l)
                training[inner[j, t] == l] = scores[:len(validation)]
                deployment.append(scores[len(validation):])
                counts.append(support)
            assert np.isfinite(training).all()
            np.savez_compressed(OUT / f'{tag}_{k}.npz', t=t, q=q, ids=ids[q], labels=y[t], training=training,
                                query=np.mean(deployment, axis=0), support=counts)
            print(tag, k, flush=True)


def run():
    import pandas as pd

    from age_hazard_evidence_n29 import ART, FEES, count
    from blind_neural_kernel_benchmark_d01 import allocation
    from paired_view_interactions_n28 import matrices
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    roster = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{k}.csv', usecols=lambda c: c != 'Name')
                        for k in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(ids, roster.PassengerId)
    np.testing.assert_array_equal(y, roster.Transported.iloc[:n])
    group = roster.PassengerId.str[:4].astype(int).to_numpy()
    early = ~np.isin(group[:n], group[:n][later])
    regs, bills, berth, party = matrices(roster)
    cabin = roster.Cabin.str.split('/', expand=True)
    money = roster[FEES].to_numpy(float)
    activity = money > 0
    sleep = roster.CryoSleep.eq(True).to_numpy()
    zero = ~activity.any(1)
    receipts = 2 + np.searchsorted([150, 500, 1500], np.nan_to_num(money))
    receipts = np.where(np.isnan(money), 0, np.where(money == 0, 1, receipts))
    def categorical(values):
        return pd.factorize(values.astype('string').fillna('?'), sort=True)[0]

    reg_marks = np.column_stack([*(categorical(roster[k]) for k in ('HomePlanet', 'Destination', 'CryoSleep', 'VIP')),
                                 1 + np.searchsorted([12, 20, 38, 57], roster.Age.fillna(-1)) - roster.Age.isna()])
    cabin_marks = np.column_stack((categorical(cabin[0]), categorical(cabin[2]),
                                   1 + np.searchsorted([200, 500, 1000, 1500], pd.to_numeric(cabin[1]).fillna(-1)) - cabin[1].isna()))
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as z:
        np.testing.assert_array_equal(ids, z['ids'])
        conf = z['conf'].clip(.0001, 7)
    band = 5 * parent + np.digitize(conf, [.2, .6, 1.3, 2.5])
    cells = [10 * (reg_marks[:, 0] * 3 + reg_marks[:, 2]) + band,
             10 * (2 * activity[:, [1, 2]].any(1).astype(int) + activity[:, [0, 3, 4]].any(1)) + band,
             10 * (cabin_marks[:, 0] * 3 + cabin_marks[:, 1]) + band]
    folds = [group[:n] * 4 // (group.max() + 1) if k == 'contiguous' else allocation(group[:n], k, 4) for k in TAGS]
    inner = [allocation(group[:n], k + '-decoder', 3) for k in TAGS]
    OUT.mkdir(exist_ok=True)
    packet = dict(ids=ids, y=y, group=group, folds=np.stack(folds), inner=np.stack(inner), early=early, context=party[:, :2])
    for j, name in enumerate(BLOCKS):
        packet['x_' + name] = (regs, bills, berth)[j]
        packet['marks_' + name] = (reg_marks, receipts, cabin_marks)[j].astype(int)
        packet['cells_' + name] = cells[j]
    np.savez_compressed(OUT / 'design.npz', **packet)
    subprocess.run([str(ROOT / '.venv-neural/bin/python'), __file__, 'worker'], check=True)

    wrong = parent[:n] != y
    scopes = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=later)
    solo = ~roster.PassengerId.str[:4].duplicated(keep=False).to_numpy()
    mix = activity[:, [1, 2]].any(1) & activity[:, [0, 3, 4]].any(1) & roster.CryoSleep.eq(False).to_numpy()
    scopes.update(solo_mixed=known & solo[:n] & mix[:n], solo_zero_sleep=known & solo[:n] & zero[:n] & sleep[:n])

    def measure(flag):
        return {k: count(flag[:n], mask, wrong) for k, mask in scopes.items()} | {'test': int(flag[n:].sum())}

    results, decisions = {}, []
    raw = np.column_stack((regs, bills, berth, party[:, :2]))
    signed_prior = np.where(parent, conf, -conf)
    for i, tag in enumerate(TAGS):
        p = np.full((len(ids), len(MODES)), np.nan)
        fit_support = []
        for k in range(5):
            t = np.flatnonzero(early & (folds[i] != k))
            q = np.flatnonzero(folds[i] == k) if k < 4 else np.arange(n, len(ids))
            with np.load(OUT / f'{tag}_{k}.npz') as z:
                for key, expected in (('t', t), ('q', q), ('ids', ids[q]), ('labels', y[t])):
                    np.testing.assert_array_equal(z[key], expected)
                tr, ts = z['training'], z['query']
                fit_support.append(z['support'].tolist())
            p[q] = fit_readout(raw, y, signed_prior, inner[i], t, q, tr, ts)
        assert np.isfinite(p).all()
        direct, product, joint, placebo = ((p >= .5) != parent[:, None]).T
        flags = dict(direct=direct, product=product, joint=joint, placebo=placebo,
                     fitted_blocks_only=joint & ~product & ~direct & ~placebo,
                     both=joint & product & ~direct & ~placebo)
        decisions.append(flags)
        results[tag] = dict(correct=dict(zip(MODES, ((p[:n][known] >= .5) == y[known, None]).sum(0).tolist())),
                            actions={k: measure(v) for k, v in flags.items()}, support=fit_support)
        np.savez_compressed(OUT / f'{tag}_results.npz', ids=ids, y=y, parent=parent, p=p, **flags)
        print(tag, results[tag]['correct'], results[tag]['actions']['fitted_blocks_only'], flush=True)
    repeated = {k: np.count_nonzero([f[k] for f in decisions], axis=0) >= 2 for k in decisions[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611, splits=results, repeated={k: measure(v) for k, v in repeated.items()},
        method='Condition on the hypothesized outcome and hide a complete target block. Fit both the joint '
               'distribution of frequent tuples and a matched product-of-marginals over the same tuple '
               'codebook, including its remaining mass. Every training score is cross-fitted within the '
               'outer training orders. As a placebo use another order with matched coarse block and archived '
               'margin direction and band where available. Fit the readout using outcome labels only from '
               'other early bookings. The fixed archived margin reflects earlier experiments on this roster. '
               'Exact spending size within discretization bins and rare tuple identity '
               'are discarded only for the reconstruction target; the forward model keeps the original values.'), indent=2) + '\n')
    print({k: measure(v) for k, v in repeated.items()}, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['worker']:
        worker()
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            run()
