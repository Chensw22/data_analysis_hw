"""Calibrate correction probabilities from several raw challenger scores on separate bookings."""
import json

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, data
from tilted_learning_paths_n29 import split_test


def load_scores(folder, mode, ids, truth, suffix=''):
    with np.load(ART / ('nov29_' + folder) / 'aligned.npz') as packet:
        np.testing.assert_array_equal(packet['ids'], ids)
        np.testing.assert_array_equal(packet['y'], truth)
        return packet[mode + suffix]


def make_design(mode, parent, confidence, solo, paid, ids, y):
    pair = load_scores('paired_total_supervision', mode, ids, y)
    fee = load_scores('local_fee_rank_contrasts', mode, ids, y).mean(axis=1)
    mixture = logit(load_scores('booking_outcome_regimes', mode, ids, y).clip(.003, .997))
    maximum = load_scores('maximum_charge_likelihood', mode, ids, y)
    trajectory = load_scores('tilted_learning_paths', mode, ids, y, '_raw')
    signed = np.where(parent, -1., 1.)[:, None]
    alt = np.column_stack([pair[:, 2], fee[:, 1], mixture[:, 2], maximum[:, 0] + maximum[:, [2,4]].mean(1),
                           trajectory[:, :, -1].mean(1)]) * signed
    control = np.column_stack([pair[:, 0], fee[:, 0], mixture[:, 0], maximum[:, 0] + maximum[:, [1,3]].mean(1),
                               trajectory[:, 0, 2]]) * signed
    assert np.isfinite(alt).all() and np.isfinite(control).all()
    # For single bookings both group scores equal zero, denoting no opinion.
    context = np.c_[confidence, np.minimum(confidence, .7), parent, paid, solo, paid * parent,
                    confidence * parent, confidence * paid]
    pooled = np.c_[context, alt, alt - control, alt.mean(1), alt.max(1), (alt > 0).sum(1)]
    full = np.c_[pooled, alt * parent[:, None], alt * paid[:, None], alt * solo[:, None]]
    return [context, pooled, full], (alt > 0).any(1)


def run():
    frame, y, g, ids, folds, confidence, base, masks, solo = data()
    n = len(y)
    paid = frame[FEES].gt(0).any(axis=1).to_numpy()
    groups = frame.PassengerId.str[:4].to_numpy()
    report, arrays = {}, {}
    for mode, fold in folds.items():
        parent = base[mode]
        wrong = parent[:n] != y
        designs, dissent = make_design(mode, parent, confidence, solo, paid, ids, y)
        test_fold = split_test(groups[n:], mode, g, fold)
        logits = np.full((len(ids), len(designs)), np.nan)
        for k in range(8):
            hold = np.flatnonzero(fold == k)
            orders = np.unique(g[hold])
            if mode == 'random':
                orders = np.random.default_rng(29428 + k).permutation(orders)
            blocks = np.array_split(orders, 4)
            tq = n + np.flatnonzero(test_fold == k)
            if mode == 'ordered':
                sub = np.searchsorted([max(b) for b in blocks[:-1]], groups[tq])
            else:
                sub = np.array([int(s) % 4 for s in groups[tq]])
            for j, block in enumerate(blocks):
                selected = np.isin(g[hold], block)
                tr = hold[~selected & masks[mode]['all'][hold]]
                q = np.r_[hold[selected], tq[sub == j]]
                assert not np.isin(groups[tr], groups[q]).any()
                for i, matrix in enumerate(designs):
                    scale = StandardScaler().fit(matrix[tr])
                    model = LogisticRegression(C=.06, solver='newton-cholesky').fit(scale.transform(matrix[tr]), wrong[tr])
                    logits[q, i] = model.decision_function(scale.transform(matrix[q]))
        assert np.isfinite(logits).all()
        ref, pooled, full = logits.T
        rules = {'context': ref > 0, 'pooled': pooled > 0, 'interactions': full > 0,
                 'confirmed_increment': dissent & (ref <= 0) & (pooled > 0) & (full > 0)}
        result = {}
        for key, flip in rules.items():
            result[key] = {s: count(flip[:n], mask, wrong) for s, mask in masks[mode].items()}
            result[key]['test'] = int(flip[n:].sum())
        report[mode] = result
        arrays[mode] = logits
        print(mode, result['confirmed_increment'], flush=True)
    dest = ART / 'nov29_conditional_challenger_confidence'
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest / 'aligned.npz', ids=ids, y=y, **arrays)
    (ROOT / 'reports/nov23_matched_learning_curve/conditional_challenger_confidence.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
