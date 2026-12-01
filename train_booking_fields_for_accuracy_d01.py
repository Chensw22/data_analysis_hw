"""Fit exact booking outcome fields with likelihood and passenger-accuracy objectives."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT = ART / 'dec01_train_booking_fields_for_accuracy'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/train_booking_fields_for_accuracy_d01.json'
MODES = ('unary_likelihood', 'unary_accuracy', 'joint_likelihood', 'joint_accuracy')
TAGS = ('accuracy-field-56113', 'accuracy-field-31321', 'contiguous')
TEMPERATURE = .085


def booking_blocks(frame, group):
    context = frame[['Cabin', 'HomePlanet', 'Destination', 'CryoSleep']].astype('string').fillna('?').to_numpy(dtype=str)
    costs = frame[FEES].gt(0).to_numpy()
    age = frame.Age.to_numpy()
    rows = list(frame.groupby(group).indices.values())
    for size in sorted({len(v) for v in rows}):
        members = np.stack([v for v in rows if len(v) == size])
        states = ((np.arange(1 << size)[:, None] >> np.arange(size)) & 1).astype(float)
        i, j = np.triu_indices(size, 1)
        a, b = members[:, i], members[:, j]
        same = (context[a] == context[b]) & (context[a] != '?')
        edges = np.stack((np.ones(a.shape), same[:, :, 0], same[:, :, 1] & same[:, :, 2], same[:, :, 3],
                          np.abs(age[a] - age[b]) <= 8, np.abs(age[a] - age[b]) >= 22,
                          (costs[a] & costs[b]).sum(2) / np.maximum(1, (costs[a] | costs[b]).sum(2))), axis=2)
        yield members, states, edges, i, j


def features(blocks, rows, prior, honest, raw):
    for all_members, states, edges, i, j in blocks:
        active = rows[all_members]
        assert (active.any(1) == active.all(1)).all()
        selected = active.all(1)
        members = all_members[selected]
        if not len(members):
            continue
        n = members.shape[1]
        margin = prior[members]
        p = expit(margin)
        residual = states[None, :, :] - p[:, None, :]
        own = honest[members] / 3
        companions = (own.sum(1, keepdims=True) - own) / max(1, n - 1)
        base_design = np.concatenate((np.stack((np.ones(own.shape), margin / 3, own, companions,
                                                own * np.log(n)), axis=2), raw[members]), axis=2)
        unary = residual @ base_design
        pair_weight = np.stack(((margin[:, i] >= 0) == (margin[:, j] >= 0),
                                abs(margin[:, i] - margin[:, j]) < 1), axis=2)
        pair = np.concatenate((edges[selected], pair_weight.astype(float)), axis=2)
        joint = (residual[:, :, i] * residual[:, :, j]) @ pair / max(1, n - 1)
        yield members, states, margin @ states.T, unary, joint


def parts(xt, parameters):
    energy = xt[2] + np.einsum('gsd,d->gs', xt[3], parameters)
    norm = logsumexp(energy, axis=1, keepdims=True)
    prob = np.exp(energy - norm)
    marginals = prob @ xt[1]
    return energy, norm, prob, marginals


def objective(parameters, bank, accuracy_weight):
    loss = 14 * (parameters @ parameters) / 2
    gradient = 14 * parameters
    for entry, observed, state_index in bank:
        energy, norm, prob, marginals = parts(entry, parameters)
        positions = np.arange(len(observed))
        direction = 2 * observed - 1
        ce = norm[:, 0] - energy[positions, state_index]
        diff = prob.copy()
        diff[positions, state_index] -= 1
        loss += (1 - accuracy_weight) * ce.sum()
        diff *= 1 - accuracy_weight
        if accuracy_weight:
            error = expit(-direction * (marginals - .5) / TEMPERATURE)
            # Rescale smooth error so its derivative near 0.5 is on the log-loss scale.
            scale = 4 * TEMPERATURE * accuracy_weight
            loss += scale * error.sum()
            dprob = (-(direction / TEMPERATURE) * error * (1 - error)) @ entry[1].T
            diff += scale * prob * (dprob - (prob * dprob).sum(1, keepdims=True))
        gradient += np.einsum('gs,gsd->d', diff, entry[3])
    return loss, gradient


def estimates(train, query, y):
    values = []
    for use_pairs in (False, True):
        def design(entry):
            members, states, offset, unary, joint = entry
            return members, states, offset, np.concatenate((unary, joint), axis=2) if use_pairs else unary

        learn = []
        for entry in map(design, train):
            outcome = y[entry[0]].astype(float)
            ix = y[entry[0]].astype(int) @ (1 << np.arange(outcome.shape[1]))
            learn.append((entry, outcome, ix))
        width = learn[0][0][3].shape[-1]
        initial = np.zeros(width)
        for weight in (0., .8):
            solution = minimize(objective, initial, args=(learn, weight), jac=True, method='L-BFGS-B',
                                options={'maxiter': 150, 'ftol': 2e-9})
            if not solution.success:
                raise RuntimeError(solution.message)
            initial = solution.x
            values.append([(entry[0], parts(entry, initial)[-1]) for entry in map(design, query)])
    return values


def fit_fold(x, extra, blocks, group, y, prior, train, query, seed):
    assert not np.isin(group[train], group[query]).any()
    bank = allocation(group[train], seed, 3)
    honest = np.full(len(group), np.nan)
    for k in range(3):
        m = boost().fit(x[train[bank != k]], y[train[bank != k]])
        honest[train[bank == k]] = m.predict(x[train[bank == k]], raw_score=True)
    honest[query] = boost().fit(x[train], y[train]).predict(x[query], raw_score=True)
    training = list(features(blocks, np.isin(np.arange(len(group)), train), prior, honest, extra))
    targets = list(features(blocks, np.isin(np.arange(len(group)), query), prior, honest, extra))
    all_values = estimates(training, targets, y)
    p = np.full((len(group), len(MODES)), np.nan)
    for k, result in enumerate(all_values):
        for members, prob in result:
            p[members, k] = prob
    assert np.isfinite(p[query]).all()
    return p[query]


def run():
    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f) for f in ('train.csv', 'test.csv')], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    np.testing.assert_array_equal(frame.Transported.iloc[:n], y)
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    excluded = np.unique(group[:n][~known | later])
    early = ~np.isin(group[:n], excluded)
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as archive:
        np.testing.assert_array_equal(archive['ids'], ids)
        prior = np.where(parent, 1., -1.) * archive['conf'].clip(0, 8)
    x = np.column_stack(matrices(frame))
    acts = frame[FEES].gt(0)
    extra = np.column_stack((acts.any(axis=1), acts.iloc[:, [1, 2]].any(axis=1) & acts.iloc[:, [0, 3, 4]].any(axis=1),
                             frame.CryoSleep.eq(True), frame.CryoSleep.isna(), frame.Age.lt(13), frame.Age.isna(),
                             frame.HomePlanet.eq('Earth'), frame.Cabin.isna()))
    blocks = list(booking_blocks(frame, group))
    roster = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=later,
                  multiple=known & frame.PassengerId.str[:4].duplicated(keep=False).to_numpy()[:n])

    def measure(flag):
        return {k: count(flag[:n], m, y != parent[:n]) for k, m in roster.items()} | {'test': int(flag[n:].sum())}

    reports, choices, bank = {}, [], {}
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        folds = group[:n] * 4 // (group.max() + 1) if tag == 'contiguous' else allocation(group[:n], tag, 4)
        score = np.full((len(ids), len(MODES)), np.nan)
        for k in range(5):
            train = np.flatnonzero(early & (folds != k))
            query = np.flatnonzero(folds == k) if k < 4 else np.arange(n, len(ids))
            score[query] = fit_fold(x, extra, blocks, group, y, prior, train, query, f'{tag}-{k}')
        votes = (score >= .5) != parent[:, None]
        u, ua, j, ja = votes.T
        rules = dict(joint_likelihood=j, joint_accuracy=ja, accuracy_only=ja & ~j,
                     accuracy_and_edges=ja & ~j & ~ua & ~u, both_objectives=ja & j & ~u & ~ua,
                     both_accuracy=ja & ua & ~j & ~u)
        review = score[:n][known].clip(.0001, .9999)
        reports[tag] = dict(actions={name: measure(v) for name, v in rules.items()},
                            correct=dict(zip(MODES, ((review >= .5) == y[known, None]).sum(0).tolist())),
                            log_loss=dict(zip(MODES, (np.logaddexp(0, logit(review)) - y[known, None] * logit(review)).mean(0).tolist())))
        choices.append(rules)
        bank[tag] = score
        print(tag, reports[tag]['correct'], reports[tag]['actions']['accuracy_and_edges'], flush=True)
    repeated = {name: np.count_nonzero([v[name] for v in choices], axis=0) >= 2 for name in choices[0]}
    report = dict(reference=59199611, partitions=reports, repeated={k: measure(v) for k, v in repeated.items()},
                  method='Learn a regularized exact probability distribution over full booking outcomes. '
                         'Compare the same unary and pair features under joint likelihood and a smooth '
                         'passenger accuracy objective stabilized by likelihood. New LightGBM inputs are '
                         'cross-fitted within the training bookings. Archived signed confidence is held '
                         'fixed across all arms. Exclude every later or incomplete comparison booking '
                         'from training. Only test marginal decisions are used for prediction.')
    np.savez_compressed(OUT / 'aligned.npz', ids=ids, y=y, parent=parent, **bank, **repeated)
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    print(report['repeated'], flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
