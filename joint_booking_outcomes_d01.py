"""Fit a conditional random field over whole bookings and compare nested unary controls."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from five_scored_releases_d01 import load
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices

REPORT = ROOT / 'reports/nov23_matched_learning_curve/joint_booking_outcomes_d01.json'
OUT = ART / 'dec01_joint_booking_outcomes'


def state_tables(members, unary, pairs, paid, asleep, cabin):
    size = members.shape[1]
    states = ((np.arange(1 << size)[:, None] >> np.arange(size)) & 1).astype(float)
    local = unary[members]
    logits = local[:, :, 1]
    peer = (logits.sum(1)[:, None] - logits) / (size - 1)
    features = np.einsum('si,gif->gsf', states, np.concatenate([local, peer[:, :, None]], axis=2))
    if pairs:
        a, b = np.triu_indices(size, 1)
        left, right = members[:, a], members[:, b]
        pair_fields = np.stack([np.ones_like(left), paid[left] == paid[right],
                                asleep[left] & asleep[right], cabin[left] == cabin[right]], axis=2)
        same = (states[:, a] == states[:, b]).astype(float)
        pair_stats = np.einsum('sp,gpf->gsf', same, pair_fields) / (size - 1)
        features = np.concatenate([features, pair_stats], axis=2)
    return states, features


def fit_predict(groups, training, query, unary, y, controls):
    # A full order belongs exclusively to a training or query partition.
    output = np.full(len(unary), np.nan)
    for pairs in (False, True):
        blocks = []
        held = []
        for members in groups:
            for mask, destination in ((training, blocks), (query, held)):
                selected = members[mask[members[:, 0]]]
                if not len(selected):
                    continue
                assert mask[selected].all()
                states, x = state_tables(selected, unary, pairs, *controls)
                if destination is blocks:
                    label = y[selected].astype(int) @ (1 << np.arange(selected.shape[1]))
                    destination.append((x, x[np.arange(len(label)), label].sum(0)))
                else:
                    destination.append((selected, x, states))
        dim = blocks[0][0].shape[-1]
        prior = np.zeros(dim)
        prior[1] = 1.
        def loss(w):
            total = 5 * np.square(w - prior).sum()
            grad = 10 * (w - prior)
            for x, observed in blocks:
                score = x @ w
                total += logsumexp(score, axis=1).sum() - observed @ w
                grad += np.einsum('gs,gsf->f', softmax(score, axis=1), x) - observed
            return total, grad
        fit = minimize(loss, prior, jac=True, method='L-BFGS-B', options={'maxiter': 250, 'ftol': 1e-10})
        if not fit.success:
            raise RuntimeError(fit.message)
        for index, x, states in held:
            output[index] = softmax(x @ fit.x, axis=1) @ states
        yield output.copy()


def run():
    ids, y, parent, known, later, five, hard = load()
    n = len(y)
    df = pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')], ignore_index=True)
    np.testing.assert_array_equal(ids, df.PassengerId)
    g = df.PassengerId.str[:4]
    size = g.map(g.value_counts()).to_numpy()
    members = list(df.groupby(g, sort=False).indices.values())
    groups = [np.stack([m for m in members if len(m) == k]) for k in np.unique(size[size > 1])]
    for m in groups:
        assert (((m < n).all(1)) | ((m >= n).all(1))).all()
    historical = np.load(ART/'nov25_historical_nine/historical.npz')['rows']
    np.testing.assert_array_equal(later, known & ~np.isin(g[:n], g.iloc[historical]))
    paid = df[FEES].gt(0).any(axis=1).to_numpy()
    asleep = df.CryoSleep.eq(True).to_numpy()
    cabin = df.Cabin.fillna(df.PassengerId).to_numpy(str)
    controls = (paid, asleep, cabin)
    raw = np.column_stack(matrices(df))
    idx = np.arange(len(ids))
    report = {'coverage': {}, 'partitions': {}}
    scopes = {'all': np.ones(len(ids),bool), 'multi': size > 1, 'triple_or_larger': size >= 3,
              'common_five': five, 'common_fourteen': hard}
    for k in np.unique(size):
        m = size == k
        report['coverage'][int(k)] = dict(historical=int((known & ~later & m[:n]).sum()),
              previously_unseen_order_passengers=int((later & m[:n]).sum()), test=int(m[n:].sum()),
              known_wrong=int((known & m[:n] & (y != parent[:n])).sum()))
    def summarize(edit):
        result = {}
        for tag, mask in scopes.items():
            action = mask & edit
            result[tag] = dict(**count(action[:n], known, y != parent[:n]), test=int(action[n:].sum()))
        return result
    OUT.mkdir(exist_ok=True)
    masks = []
    for seed in ('d01-booking-4523','d01-booking-1087','contiguous'):
        order, ranks = np.unique(g, return_inverse=True)
        fold = np.minimum(4, ranks * 5 // len(order)) if seed == 'contiguous' else allocation(g, seed, 5)
        inner = allocation(g, seed+'-inner', 3)
        probabilities = np.full((len(ids),3), np.nan)
        for k in range(5):
            train = (idx < n) & (fold != k)
            query = fold == k
            score = np.full(len(ids), np.nan)
            def base(train_mask, predict_mask):
                learn = idx[train_mask]
                model = boost().fit(raw[learn], y[learn])
                score[predict_mask] = model.predict(raw[predict_mask], raw_score=True)
            for j in range(3):
                base(train & (inner != j), train & (inner == j))
            base(train, query)
            unary = np.column_stack([np.ones(len(ids)),score,paid,asleep,df.Age.lt(13)])
            probabilities[query] = expit(score[query,None])
            multi = query & (size > 1)
            for column, prediction in enumerate(fit_predict(groups, train, query, unary, y, controls),1):
                probabilities[multi,column] = prediction[multi]
        assert np.isfinite(probabilities).all()
        votes = probabilities >= .5
        np.savez_compressed(OUT/f'{seed}.npz', ids=ids, y=y, probabilities=probabilities)
        plans = {'joint': votes[:,2] != parent, 'unary': votes[:,1] != parent,
                 'pair_changes_unary': (votes[:,2]!=parent) & (votes[:,1]==parent),
                 'ensemble_of_both': (votes[:,2]!=parent) & (votes[:,1]!=parent)}
        plans = {key: m & (size>1) for key,m in plans.items()}
        masks.append(plans)
        performance = {}
        for tag, mask in scopes.items():
            used = mask[:n] & (size[:n]>1)
            performance[tag] = dict(n=int(used.sum()), accuracy=(votes[:n][used]==y[used,None]).mean(0).tolist(),
                                    brier=np.square(probabilities[:n][used]-y[used,None]).mean(0).tolist())
        report['partitions'][seed] = dict(accuracy_by_scope=performance, changes={k:summarize(v) for k,v in plans.items()})
        print(seed, performance['multi'], flush=True)
    report['replicated'] = {k:summarize(np.stack([a[k] for a in masks]).sum(0)>=2) for k in masks[0]}
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(report['replicated'], flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
