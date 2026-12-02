"""Estimate class-conditional likelihoods of the exact recorded service ledger."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dec02_discrete_receipt_likelihood'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/learn_discrete_receipt_likelihood_d02.json'
TAGS = ('reserved-raw-80971', 'booking_contiguous', 'berth_contiguous')
MODES = ('isolated', 'state_prefix', 'full_prefix')
ARMS = ('direct', 'isolated', 'state_prefix', 'full_prefix', 'generative_only')
SERVICES = 5
COMPONENTS = 4


def log_integer_mass(lower, upper, cutoff, center, scale):
    import torch
    from torch.nn.functional import logsigmoid

    a, b = (lower - center) / scale, (upper - center) / scale
    return logsigmoid(b) + logsigmoid(-a) + torch.log(-torch.expm1(a - b)) - logsigmoid((center - cutoff) / scale)


def tensors(values, train):
    import torch

    active = values > 0
    valid = np.where(active, values, 1.)
    pooled = np.log(valid)
    centers = np.array([pooled[train, k][active[train, k]].mean() for k in range(SERVICES)])
    widths = np.array([pooled[train, k][active[train, k]].std() for k in range(SERVICES)]).clip(.3)
    limit = (np.log(.5) - centers) / widths
    low, high = tuple((np.log(valid + d) - centers) / widths for d in (-.5, .5))
    amount = ((pooled - centers) / widths).clip(-4, 4) * active
    status = np.where(active, 2, np.where(np.isfinite(values), 1, 0))
    marks = np.eye(3)[status]
    observed = np.concatenate((marks, amount[:, :, None]), axis=2)
    indices = np.arange(SERVICES)
    reveals = (indices[:, None] > indices[None, :], indices[:, None] < indices[None, :])
    prefix = np.stack([(observed[:, None, :, :] * mask[None, :, :, None]).reshape(len(values), SERVICES, -1)
                       for mask in reveals])
    return (torch.as_tensor(status), *[torch.as_tensor(a, dtype=torch.float32) for a in (low, high, limit, prefix)])


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(OUT / 'design.npz') as z:
        ids, y, group, reserved, context, values, folds = [z[k] for k in
            ('ids', 'y', 'group', 'reserved', 'context', 'values', 'folds')]
    truth = torch.as_tensor(y.astype(np.float32))
    service = torch.eye(SERVICES)[None]
    mark_columns = (torch.arange(4 * SERVICES) % 4) != 3
    n = len(y)

    class Ledger(nn.Module):
        def __init__(self):
            super().__init__()
            self.context = nn.Sequential(nn.Linear(context.shape[1] + 1, 32), nn.LayerNorm(32), nn.SiLU())
            self.service = nn.Sequential(nn.Linear(32 + 5 * SERVICES, 37), nn.SiLU(),
                                         nn.Linear(37, 3 + 3 * COMPONENTS))

        def forward(self, meta, label, sequence, status, low, high, cutoff):
            h = self.context(torch.column_stack((meta, label)))
            details = torch.cat((h[:, None].expand(-1, SERVICES, -1), service.expand(len(meta), -1, -1), sequence), 2)
            state, weight, center, log_scale = self.service(details).split((3, COMPONENTS, COMPONENTS, COMPONENTS), 2)
            state = state.log_softmax(2).gather(2, status[:, :, None]).squeeze(2)
            scale = .075 + 1.75 * log_scale.sigmoid()
            amount = log_integer_mass(low[:, :, None], high[:, :, None], cutoff[None, :, None], center, scale)
            positive = (weight.log_softmax(2) + amount).logsumexp(2)
            return (state + torch.where(status == 2, positive, 0.)).sum(1)

    def estimate(train, query, seed):
        status, lower, upper, cap, directions = tensors(values, train)
        x = torch.as_tensor(((context - context[train].mean(0)) / context[train].std(0).clip(.15)).clip(-6, 6),
                            dtype=torch.float32)
        results = []
        for mode in range(len(MODES)):
            if mode == 0:
                prefix = torch.zeros_like(directions)
            elif mode == 1:
                prefix = directions * mark_columns
            else:
                prefix = directions
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = Ledger()
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0023, weight_decay=.03)
            for epoch in range(16):
                for rows in np.array_split(rng.permutation(train), int(np.ceil(len(train) / 288))):
                    choice = int(rng.integers(2))
                    ll = model(x[rows], truth[rows], prefix[choice, rows], status[rows], lower[rows], upper[rows], cap)
                    loss = -ll.mean() / SERVICES
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            with torch.no_grad():
                scores = []
                for label in (0., 1.):
                    fitted = [model(x[query], torch.full((len(query),), label), p[query], status[query],
                                    lower[query], upper[query], cap) for p in prefix]
                    scores.append(torch.logsumexp(torch.stack(fitted), 0) - np.log(2.))
            results.append((scores[1] - scores[0]).numpy())
        return np.column_stack(results).clip(-10, 10)

    for j, (tag, fold) in enumerate(zip(TAGS, folds, strict=True)):
        for k in range(5):
            train = np.flatnonzero(~reserved[:n] & (fold[:n] != k))
            query = np.flatnonzero(fold == k)
            path = OUT / f'{tag}_{k}.npz'
            if path.exists():
                with np.load(path) as old:
                    for key, value in [('ids', ids), ('train', train), ('query', query), ('labels', y[train])]:
                        np.testing.assert_array_equal(old[key], value)
                    assert np.isfinite(old['train_ll']).all() and np.isfinite(old['query_ll']).all()
                continue
            with np.load(OUT / f'{tag}_{k}_bank.npz') as z:
                for key, expected in [('ids', ids), ('t', train), ('q', query)]:
                    np.testing.assert_array_equal(z[key], expected)
                bank = z['bank']
            train_ll = np.full((len(train), len(MODES)), np.nan)
            held_ll = []
            for h in range(3):
                belongs = bank[train] == h
                source = train[~belongs]
                held = np.r_[train[belongs], query]
                assert not reserved[source].any() and not np.isin(group[source], group[held]).any()
                evidence = estimate(source, held, 6419 + 41*j + 5*k + h)
                num = int(belongs.sum())
                train_ll[belongs] = evidence[:num]
                held_ll.append(evidence[num:])
            assert np.isfinite(train_ll).all() and np.isfinite(held_ll).all()
            np.savez_compressed(path, ids=ids, train=train, query=query, labels=y[train], train_ll=train_ll,
                                query_ll=np.mean(held_ll, axis=0))
            print(tag, k, flush=True)


def run():
    import pandas as pd
    from scipy.special import logit
    from sklearn.linear_model import LogisticRegression

    from age_hazard_evidence_n29 import FEES, count
    from learn_three_action_repair_policy_d02 import OUT as PROXY
    from paired_view_interactions_n28 import matrices
    from route_archived_corrections_on_later_bookings_d02 import OUT as HISTORY
    from scored_missing_receipts_d01 import load

    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    with np.load(PROXY / 'design.npz') as z:
        np.testing.assert_array_equal(z['ids'], ids)
        np.testing.assert_array_equal(z['y'], y)
        group, reserved, folds = [z[k] for k in ('group', 'reserved', 'folds')]
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{part}.csv', usecols=lambda field: field != 'Name')
                       for part in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(y, frame.Transported.iloc[:n])
    registration, _, berth, party = matrices(frame.drop(columns='Transported'))
    context = np.column_stack((registration, berth, party))
    values = frame[FEES].to_numpy(float)
    observed = values[np.isfinite(values)]
    assert np.array_equal(observed, observed.round()) and observed.min() >= 0
    assert reserved[np.flatnonzero(later)].all() and reserved[n:].all()
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'design.npz', ids=ids, y=y, group=group, reserved=reserved, context=context,
                        values=values, folds=folds)
    for tag in TAGS:
        for k in range(5):
            with np.load(PROXY / f'{tag}_{k}_references.npz') as z:
                np.testing.assert_array_equal(z['ids'], ids)
                np.savez_compressed(OUT / f'{tag}_{k}_bank.npz', ids=ids, t=z['train'], q=z['query'], bank=z['bank'])
    subprocess.run([str(ROOT / '.venv-neural/bin/python'), __file__, 'worker'], check=True)

    with np.load(HISTORY / 'actions.npz') as previous:
        for key, value in [('ids', ids), ('y', y), ('parent', parent)]:
            np.testing.assert_array_equal(previous[key], value)
        uncovered = ~previous['full'].any(1)
    wrong = y != parent[:n]
    positive = values > 0
    mixed = positive[:, [1, 2]].any(1) & positive[:, [0, 3, 4]].any(1)
    sleeping = frame.CryoSleep.eq(True).to_numpy() & ~positive.any(1)
    scopes = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=later,
                  uncovered=known & persistent[:n] & uncovered[:n], mixed=known & mixed[:n], sleeping=known & sleeping[:n])
    assert (scopes['uncovered'] & wrong).sum() == 482

    def measure(flag):
        return {name: count(flag[:n], selected, wrong) for name, selected in scopes.items()} | {'test': int(flag[n:].sum())}

    results, actions = {}, []
    for tag in TAGS:
        probabilities = np.full((len(ids), len(ARMS)), np.nan)
        learned = []
        for k in range(5):
            with np.load(OUT / f'{tag}_{k}.npz') as flow, np.load(PROXY / f'{tag}_{k}_references.npz') as ref:
                train, query = flow['train'], flow['query']
                for key, vector in [('ids', ids), ('train', train), ('query', query), ('y_train', y[train])]:
                    np.testing.assert_array_equal(ref[key], vector)
                base_train = logit(ref['train_scores'].clip(.001, .999))
                base_query = logit(ref['query_scores'].clip(.001, .999))
                train_ll, query_ll = flow['train_ll'], flow['query_ll']
            native = (base_train, base_query)
            designs = [native] + [(np.c_[base_train, x], np.c_[base_query, z]) for x, z in zip(train_ll.T, query_ll.T)]
            clean_context = (context - context[train].mean(0)) / context[train].std(0).clip(.15)
            designs.append((np.c_[clean_context[train], train_ll[:, -1]], np.c_[clean_context[query], query_ll[:, -1]]))
            weights = []
            for m, (a, b) in enumerate(designs):
                scale = a.std(0).clip(.3)
                model = LogisticRegression(C=.08, max_iter=300).fit(a/scale, y[train])
                probabilities[query, m] = model.predict_proba(b/scale)[:, 1]
                weights.append(model.coef_[0, -1].item() / scale[-1])
            learned.append(weights)
        assert np.isfinite(probabilities).all()
        changed = (probabilities >= .5) != parent[:, None]
        proposals = dict(zip(ARMS, changed.T, strict=True))
        proposals['amount_prefix_only'] = changed[:, 3] & ~changed[:, :3].any(1)
        proposals['generative_agreement'] = proposals['amount_prefix_only'] & changed[:, 4]
        actions.append(proposals)
        correct = (probabilities[:n] >= .5) == y[:, None]
        results[tag] = dict(correct=dict(zip(ARMS, correct[known].sum(0).tolist(), strict=True)),
                            later_correct=dict(zip(ARMS, correct[later].sum(0).tolist(), strict=True)),
                            last_coefficient=learned, decisions={key: measure(flag) for key, flag in proposals.items()})
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, parent=parent, probabilities=probabilities, **proposals)
        print(tag, results[tag]['correct'], results[tag]['decisions']['amount_prefix_only']['later'], flush=True)
    repeated = {key: np.count_nonzero([v[key] for v in actions], axis=0) >= 2 for key in actions[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    scores = {key: measure(v) for key, v in repeated.items()}
    REPORT.write_text(json.dumps(dict(reference=59199611, scopes={key: int((wrong & val).sum()) for key, val in scopes.items()},
        splits=results, repeated=scores, method='Model recorded missing, zero and positive state probabilities and '
        'conditional positive integer probability mass on a log-fee scale. The generative network compares the ledger '
        'likelihood under both outcome hypotheses, with an equal mixture of the forward and reverse reveal orders. '
        'Compare independent service entries, previous service states, and previous states with their exact '
        'values. For each arm both observed outcome hypotheses use the same training-only feature scaling. Base tree '
        'forecasts and likelihood ratio calibration both use matching held-booking cross-fits. The historically scored '
        'reference is used to measure repairs only, with all reserved bookings withheld in the complete new pipeline.'),
        indent=2) + '\n')
    print('repeated', {key: (r['all'], r['later'], r['uncovered'], r['test']) for key, r in scores.items()}, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['worker']:
        worker()
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            run()
