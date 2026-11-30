"""Search both levels of a shallow tree jointly on cross-fitted manifest residuals."""
import json

import numpy as np
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from joint_booking_interactions_n30 import OUT as BOOKING
from map_broad_rescue_overlap_n30 import opinion_panels
from paired_view_interactions_n28 import matrices
from sparse_boolean_clauses_n26 import predicates
from three_tied_releases_n30 import data

OUT = ART / 'nov30_joint_split_search'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/joint_split_search_n30.json'


def leaf_sums(bank, weights):
    joint = bank.T @ (bank * weights[:, None])
    marginal = joint.diagonal()
    return np.stack([weights.sum() - marginal[:, None] - marginal[None, :] + joint,
                     marginal[None, :] - joint, marginal[:, None] - joint, joint])


def boost(x, fields, target, initial, evaluation, greedy):
    """Use four disjoint leaves and a shared second split in either search."""
    bank = x.astype(np.float32)
    support = leaf_sums(bank, np.ones(len(x), np.float32))
    allowed = (support.min(0) >= 12) & (fields[:, None] != fields[None, :])
    eligible = np.flatnonzero(allowed.any(1))
    fit = initial.copy()
    prediction = evaluation[1].copy()
    chosen = []
    for _ in range(64):
        probability = expit(fit)
        gradient = leaf_sums(bank, (target - probability).astype(np.float32))
        hessian = leaf_sums(bank, (probability * (1 - probability)).astype(np.float32))
        gain = np.sum(gradient**2 / (hessian + 6.), axis=0)
        gain[~allowed] = -np.inf
        if greedy:
            # Collapsing the second level gives the exact penalized single-split gain.
            a = gradient[:, :, 0].reshape(2, 2, -1).sum(1)
            b = hessian[:, :, 0].reshape(2, 2, -1).sum(1)
            i = eligible[np.argmax((a*a/(b+6.)).sum(0)[eligible])]
            j = np.argmax(gain[i])
        else:
            i, j = np.unravel_index(np.argmax(gain), gain.shape)
        step = .2 * gradient[:, i, j] / (hessian[:, i, j] + 6.)
        for values, logits in [(x, fit), (evaluation[0], prediction)]:
            logits += step[2*values[:, i] + values[:, j]]
        chosen.append([int(i), int(j)])
    return prediction, chosen


def score(manifest, x, fields, y, groups, train, query):
    assert not np.isin(groups[train], groups[query]).any()
    init = np.zeros(len(train))
    estimates = []
    for a, h in GroupKFold(3, shuffle=True, random_state=38491).split(train, groups=groups[train]):
        assert not np.isin(groups[train[a]], groups[train[h]]).any()
        m = tree().fit(manifest[train[a]], y[train[a]])
        init[h] = m.predict(manifest[train[h]], raw_score=True)
        estimates.append(m.predict(manifest[query], raw_score=True))
    prior = np.mean(estimates, axis=0)
    bets, programs = [], []
    for greedy in (True, False):
        pred, program = boost(x[train], fields, y[train], init, (x[query], prior), greedy)
        bets.append(pred)
        programs.append(program)
    return np.column_stack([prior, *bets]), programs


def run():
    frame, y, _, ids, folds, conf, base, masks, _, same = data()
    n = len(y)
    groups = frame.PassengerId.str[:4].to_numpy()
    manifest = np.column_stack(matrices(frame))
    binary, names, fields = predicates(frame, groups)
    half = len(names)//2
    x = binary[:, :half].astype(np.uint8)
    fields = fields[:half]
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'], ids)
        blind = z['blind']
    _, opinions = opinion_panels(frame, y, ids, folds, base, blind, frame[FEES].gt(0).any(axis=1).to_numpy())
    silent = blind[:n] & ~opinions[0][:n].any(1) & ~opinions[1][:n].any(1)
    assert silent.sum() == 5768 and (silent & (base['random'][:n]!=y)).sum() == 554
    out = {}
    selections = {}
    OUT.mkdir(exist_ok=True)
    for tag, fold in folds.items():
        # Test passengers, like labeled ones, receive a fit excluding 1/8 of training orders.
        if tag == 'ordered':
            bounds = [groups[:n][fold==k].max() for k in range(7)]
            assert sorted(bounds) == bounds
            test_fold = np.searchsorted(bounds, groups[n:])
        else:
            order, ix = np.unique(groups[n:], return_inverse=True)
            test_fold = np.random.default_rng(38393).integers(8, size=len(order))[ix]
        raw = np.full((len(frame),3), np.nan)
        for k in range(8):
            train = np.flatnonzero(fold != k)
            query = np.r_[np.flatnonzero(fold == k), n+np.flatnonzero(test_fold == k)]
            path = OUT/f'{tag}_{k}.npz'
            if not path.exists():
                pred, programs = score(manifest, x, fields, y, groups, train, query)
                np.savez_compressed(path, ids=ids[query], train=train, y=y[train], odds=pred, splits=programs)
            with np.load(path) as z:
                for key, v in [('ids', ids[query]), ('train', train), ('y', y[train])]:
                    np.testing.assert_array_equal(z[key], v)
                raw[query] = z['odds']
        assert np.isfinite(raw).all()
        side = np.where(base[tag], -1., 1.)
        prior, greedy, joint = (raw*side[:,None]).T
        rules = dict(direct=joint>0, joint_crosses_prior=(joint>0)&(prior<=0),
                     unique_to_joint=(joint>0)&(prior<=0)&(greedy<=0),
                     shared_gain=(joint>0)&(greedy>0)&(prior<=0),
                     exceeds_parent_margin=(joint>0)&(joint-np.maximum(prior,greedy)>conf))
        scopes = dict(all=masks[tag]['all'], new_orders=masks[tag]['new_orders'], six_unreached=blind[:n], silent=silent)
        selections[tag] = {k: flag & same[tag] for k,flag in rules.items()}
        result = {'loss_prior_greedy_joint': (np.logaddexp(0,raw[:n])-y[:,None]*raw[:n]).mean(0).tolist(),
                  'rules': {}}
        for key, change in selections[tag].items():
            result['rules'][key] = {s:count(change[:n], region, y != base[tag][:n]) for s,region in scopes.items()}
            result['rules'][key]['test'] = int(change[n:].sum())
        out[tag] = result
        print(tag, result, flush=True)
    aggregate = {}
    agree = base['random']==base['ordered']
    for key in selections['random']:
        change = selections['random'][key] & selections['ordered'][key] & agree
        aggregate[key] = {s:count(change[:n], region, y != base['random'][:n]) for s,region in scopes.items()}
        aggregate[key]['test'] = int(change[n:].sum())
    out['repeat'] = aggregate
    out['method'] = ('Exhaustively compare all two-field, four-leaf splits versus selecting the first split greedily. '
                     'Both use the same three-fold out-of-order tree logits as offset, same predicates, 64 rounds and shrinkage. '
                     'Each test booking is assigned a held fold within each protocol. The strict silent set is assessed only on training rows. '
                     'Repeated local counts are restricted to the same passenger and same incumbent direction.')
    REPORT.write_text(json.dumps(out, indent=2)+'\n')
    print('repeat', aggregate, flush=True)


if __name__=='__main__':
    with threadpool_limits(2):
        run()
