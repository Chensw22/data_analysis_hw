"""Reconstruct the joint outcome/receipt distribution from binary parity predictions."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from four_tied_releases_n30 import data
from joint_split_search_n30 import OUT as SEARCH
from locate_unrecovered_passengers_n30 import inventory
from paired_view_interactions_n28 import matrices
from route_consensus_age_receipt_n30 import membership

OUT = ART / 'nov30_parity_receipt_conditioning'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/parity_receipt_conditioning_n30.json'
SEED = 60917
# Three receipt bits record any retail use, any personal use, and a total exceeding 1000.
# The fourth bit records transport. The 15 nonconstant parities determine all 16 masses.
CODES = np.array([[(state & mask).bit_count() % 2 for mask in range(16)] for state in range(16)])
BASIS = 1 - 2 * CODES
STATES = np.arange(8)
VALID = np.tile(STATES != 4, 2)


def receipt(amounts):
    return ((amounts[:, [1, 2]] > 0).any(1).astype(int)
            + 2 * (amounts[:, [0, 3, 4]] > 0).any(1)
            + 4 * (np.nansum(amounts, axis=1) > 1000))


def simplex(rows):
    ranked = -np.sort(-rows, axis=1)
    offsets = (ranked.cumsum(1) - 1) / np.arange(1, rows.shape[1]+1)
    index = (ranked > offsets).sum(1) - 1
    return (rows - offsets[np.arange(len(rows)), index, None]).clip(0)


def fit(context, amounts, state, missing, y, t, q):
    clean = t[missing[t] == 0]
    target = state[clean] + 8 * y[clean]
    direct_x = np.c_[context, CODES[state][:, [1, 2, 4]]]
    direct = tree().fit(direct_x[clean], y[clean]).predict_proba(direct_x[q])[:, 1]
    moments = np.ones((len(q), 16))
    for mask in range(1, 16):
        labels = CODES[target, mask]
        model = tree().set_params(n_jobs=1).fit(context[clean], labels)
        moments[:, mask] = 1 - 2 * model.predict_proba(context[q])[:, 1]
    prob = np.zeros_like(moments)
    reconstructed = simplex((moments @ BASIS.T / 16)[:, VALID])
    prior = np.bincount(target, minlength=16) / len(target)
    prob[:, VALID] = .96 * reconstructed + .04 * prior[VALID]
    np.testing.assert_allclose(prob.sum(1), 1)
    joint = prob.reshape(-1, 2, 8)
    exact = joint[np.arange(len(q)), :, state[q]]
    marginal = joint[:, 1].sum(axis=1)
    corrected = np.empty(len(q))
    for pattern in np.unique(missing[q]):
        rows = np.flatnonzero(missing[q] == pattern)
        # Hide the same individual service fields in all complete training receipts.
        # This estimates P(observed receipt | complete state, missing pattern).
        kept = (pattern & (1 << np.arange(5))) == 0
        observed = receipt(np.where(kept, amounts[clean], np.nan))
        channel = np.zeros((8, 8))
        np.add.at(channel, (state[clean], observed), 1)
        channel /= channel.sum(1, keepdims=True).clip(1)
        weight = channel[:, state[q[rows]]].T
        posterior = (joint[rows] * weight[:, None, :]).sum(2)
        assert (posterior.sum(1) > 0).all()
        corrected[rows] = posterior[:, 1] / posterior.sum(1)
    exact = exact[:, 1] / exact.sum(1)
    np.testing.assert_allclose(exact[missing[q] == 0], corrected[missing[q] == 0])
    return np.column_stack([direct, marginal, exact, corrected])


def rules(scores, parent, conf, agree):
    direct, marginal, exact, noise = logit(scores.clip(.001, .999)).T
    direction = np.where(parent, -1, 1)
    d, m, e, c = [direction * s for s in (direct, marginal, exact, noise)]
    return {name: agree & v for name, v in dict(
        direct=d > 0, exact=e > 0, noise=c > 0,
        both_methods=(c > 0) & (d > 0),
        joint_only=(c > 0) & (d <= 0),
        learned_receipt=(c > 0) & (c-m > conf) & (c-d > conf),
        corroborated_receipt=(c > 0) & (d > 0) & (c-m > conf),
        noise_crossing=(c > 0) & (e <= 0),
    ).items()}


def run():
    f, y, _, ids, folds, conf, base, masks, _, same = data()
    n = len(y)
    g = f.PassengerId.str[:4].to_numpy()
    reg, _, berth, party = matrices(f)
    context = np.c_[reg, berth, party]
    amounts = f[FEES].to_numpy()
    missing = (np.isnan(amounts) * (1 << np.arange(5))).sum(axis=1)
    state = receipt(amounts)
    idx = pd.Index(ids)
    ref = base['random']
    agree = same['random'] & same['ordered'] & (ref == base['ordered'])
    silent, recovered = inventory(f, y, ids, folds, conf, base)
    blind = silent & ~recovered & agree[:n]
    wrong = y != ref[:n]
    assert (blind & wrong).sum() == 512
    with np.load(ART / 'nov30_mixed_receipt_dissent_panel/aligned.npz') as archive:
        np.testing.assert_array_equal(archive['ids'], ids)
        scope178 = archive['scope178'][:n]
    zero = (state == 0) & (missing == 0)
    paid = (state & 3) > 0
    regions = dict(all=np.ones(n, bool), fresh=masks['random']['new_orders'],
                   blind512=blind, zero_false_positive=zero[:n] & ref[:n],
                   paid_false_negative=paid[:n] & ~ref[:n], mixed178=scope178)
    def statistics(change):
        result = {key: count(change[:n], mask, wrong) for key, mask in regions.items()}
        result.update(test=int(change[n:].sum()), test_to_transport=int((change[n:] & ~ref[n:]).sum()))
        return result
    extra = np.full(n, -1)
    for k, (_, h) in enumerate(GroupKFold(8, shuffle=True, random_state=SEED).split(g[:n], groups=g[:n])):
        extra[h] = k
    test_fold = membership(g[n:], str(SEED), g[:n], extra)
    OUT.mkdir(exist_ok=True)
    flags, stats, individual = {}, {}, {}
    for tag, fold in dict(**folds, extra=extra).items():
        scores = np.full((len(ids), 4), np.nan)
        for k in range(8):
            t = np.flatnonzero(fold != k)
            if tag in folds:
                with np.load(SEARCH / f'{tag}_{k}.npz') as packet:
                    q = idx.get_indexer(packet['ids'])
            else:
                q = np.r_[np.flatnonzero(fold == k), n + np.flatnonzero(test_fold == k)]
            assert (q >= 0).all() and not np.isin(g[t], g[q]).any() and np.isnan(scores[q]).all()
            np.testing.assert_array_equal(q[q < n], np.flatnonzero(fold == k))
            path = OUT / f'{tag}_{k}.npz'
            if not path.exists():
                prediction = fit(context, amounts, state, missing, y, t, q)
                np.savez_compressed(path, ids=ids[q], t=t, labels=y[t], scores=prediction)
            with np.load(path) as saved:
                for name, expected in [('ids', ids[q]), ('t', t), ('labels', y[t])]:
                    np.testing.assert_array_equal(saved[name], expected)
                scores[q] = saved['scores']
        assert np.isfinite(scores).all()
        flags[tag] = rules(scores, ref, conf, agree)
        stats[tag] = {name: statistics(v) for name, v in flags[tag].items()}
        individual[tag] = dict(zip(['direct', 'marginal', 'exact', 'noise'],
                                    ((scores[:n] >= .5) == y[:, None]).mean(0).tolist()))
        print(tag, stats[tag]['corroborated_receipt'], flush=True)
    combined = {}
    for name in flags['random']:
        support = np.stack([v[name] for v in flags.values()]).sum(0)
        for level in (2, 3):
            combined[f'{level}_{name}'] = support >= level
    stats['replicated'] = {name: statistics(v) for name, v in combined.items()}
    np.savez_compressed(OUT / 'aligned.npz', ids=ids, y=y, agree=agree, **combined)
    report = dict(individual=individual, results=stats,
                  method='Binary parity tasks on four joint outcome/receipt bits. Invert predicted conditional moments with a Walsh transform, project onto the valid simplex and shrink 4% to the fold prior. Direct binary fit uses identical clean training rows and the observed receipt bits. For missing fees simulate the same missing pattern on complete training purchases to estimate the observation channel. Three independent whole-booking allocations overlap in their training labels. Every released edit is confined to four-way parent agreement, and changes the shared parent direction.')
    REPORT.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
