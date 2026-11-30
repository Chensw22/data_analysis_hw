"""Compare additive outcome evidence with independent triggering and blocking mechanisms."""
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from joint_booking_interactions_n30 import OUT as BOOKING
from map_broad_rescue_overlap_n30 import opinion_panels
from paired_view_interactions_n28 import matrices
from three_tied_releases_n30 import data


OUT = ART / 'nov30_competing_manifest_triggers'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/competing_manifest_triggers_n30.json'
PENALTY = 2.


def response(xs, weights):
    # For the specified class, at least one mechanism must trigger and every blocker must abstain.
    logits = [x @ w for x, w in zip(xs, weights, strict=True)]
    trigger = np.stack([z[:, 0] for z in logits], axis=1)
    block = np.stack([z[:, 1] for z in logits], axis=1)
    no_trigger = -np.logaddexp(0., trigger).sum(axis=1)
    triggered = -np.expm1(no_trigger)
    logp = np.log(triggered) - np.logaddexp(0., block).sum(axis=1)
    derivative = [expit(trigger) * (np.exp(no_trigger)/triggered)[:, None], -expit(block)]
    return logp, np.stack(derivative, axis=2)


def fit_outcome(xs, labels, q):
    sizes = np.cumsum([0] + [2 * x.shape[1] for x in xs])
    def unpack(params):
        return [params[a:b].reshape(-1, 2) for a, b in zip(sizes[:-1], sizes[1:], strict=True)]
    def loss(params):
        weights = unpack(params)
        logp, derivative = response(xs, weights)
        log_complement = np.log(-np.expm1(logp))
        residual = -labels + (1.-labels) * np.exp(logp - log_complement)
        grad = [(x.T @ (residual[:, None] * derivative[:, j])) + PENALTY*w
                for j, (x, w) in enumerate(zip(xs, weights, strict=True))]
        value = -np.where(labels, logp, log_complement).sum() + .5*PENALTY*params@params
        return value, np.concatenate([v.ravel() for v in grad])
    start = np.zeros(sizes[-1])
    for w in unpack(start):
        w[0] = [-1., -2.5]
    opt = minimize(loss, start, jac=True, method='L-BFGS-B',
                   options=dict(maxiter=450, ftol=2.e-8))
    if not opt.success:
        raise RuntimeError(opt.message)
    logp, _ = response(q, unpack(opt.x))
    return logp - np.log(-np.expm1(logp))


def fit(views, y, t, q):
    train, query = [], []
    for raw in views:
        mu = raw[t].mean(0)
        scale = np.maximum(raw[t].std(0), .22)
        z = np.clip((raw-mu)/scale, -6., 6.)
        train.append(np.c_[np.ones(len(t)), z[t]])
        query.append(np.c_[np.ones(len(q)), z[q]])
    regular = LogisticRegression(C=1./PENALTY, solver='lbfgs', max_iter=800)
    regular.fit(np.column_stack([x[:, 1:] for x in train]), y[t])
    control = regular.decision_function(np.column_stack([x[:, 1:] for x in query]))
    positive = fit_outcome(train, y[t].astype(float), query)
    negative = -fit_outcome(train, 1.-y[t], query)
    return np.column_stack([control, positive, negative])


def decisions(scores, parent, conf):
    signed = np.where(parent, -1., 1.)[:, None] * scores
    control, trigger, block = signed.T
    both = (trigger > 0) & (block > 0)
    return {'additive': control > 0,
            'both_directions': both,
            'both_new_over_additive': both & (control <= 0),
            'both_increment_exceeds_margin': both & (np.minimum(trigger, block)-control > conf)}


def run():
    f, y, _, ids, folds, conf, parent, masks, _, _ = data()
    n = len(y)
    groups = f.PassengerId.str[:4].to_numpy()
    views = matrices(f)
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'], ids)
        blind = z['blind']
    paid = f[FEES].gt(0).any(axis=1).to_numpy()
    _, opinions = opinion_panels(f, y, ids, folds, parent, blind, paid)
    silent = blind[:n] & ~opinions[0][:n].any(1) & ~opinions[1][:n].any(1)
    assert silent.sum() == 5768 and (silent & (parent['random'][:n] != y)).sum() == 554
    OUT.mkdir(exist_ok=True)
    report = {}
    decisions_by_fit = {}
    for tag, fold in folds.items():
        scores = np.zeros((len(f), 3))
        for k in range(9):
            t = np.flatnonzero(fold != k)
            q = np.flatnonzero(fold == k) if k < 8 else np.arange(n, len(f))
            assert not np.isin(groups[t], groups[q]).any()
            path = OUT/(f'{tag}_{k}.npz' if k < 8 else 'test.npz')
            if not path.exists():
                p = fit(views, y, t, q)
                np.savez_compressed(path, ids=ids[q], labels=y[t], t=t, scores=p)
            with np.load(path) as z:
                for key, expected in [('ids', ids[q]), ('labels', y[t]), ('t', t)]:
                    np.testing.assert_array_equal(z[key], expected)
                scores[q] = z['scores']
        assert np.isfinite(scores).all()
        b = parent[tag]
        wrong = b[:n] != y
        decisions_by_fit[tag] = decisions(scores, b, conf)
        report[tag] = {}
        for key, edits in decisions_by_fit[tag].items():
            report[tag][key] = {scope:count(edits[:n],mask,wrong) for scope, mask in
                                dict(all=masks[tag]['all'], fresh=masks[tag]['new_orders'],
                                     blind=blind[:n], silent=silent).items()}
            report[tag][key]['test'] = int(edits[n:].sum())
        known = masks[tag]['all']
        report[tag]['model_accuracy_replayable'] = dict(zip(['additive', 'positive_trigger', 'negative_trigger'],
            ((scores[:n][known]>=0)==y[known, None]).mean(0).tolist(),strict=True))
        print(tag, report[tag], flush=True)
    same_parent = parent['random'][:n] == parent['ordered'][:n]
    both_known = masks['random']['all'] & masks['ordered']['all'] & same_parent
    report['passengers_selected_in_both'] = {}
    for key, edits in decisions_by_fit['random'].items():
        repeated = edits[:n] & decisions_by_fit['ordered'][key][:n]
        report['passengers_selected_in_both'][key] = {
            scope:count(repeated, mask & both_known, parent['random'][:n] != y)
            for scope, mask in dict(all=both_known, blind=blind[:n], silent=silent).items()}
    report['method'] = ('Four views (registration, spending, cabin, other booking members) each supply a Bernoulli '
        'trigger and blocker. Fit P(class|x) = (1-product(1-trigger)) * product(1-block) end-to-end on outer '
        'training bookings. Fit both outcome encodings, and a ridge logistic control on the same predictors. '
        'Report standalone and incumbent decisions over all replayable rows and pre-existing missed populations. '
        'The full-fit test counts are shared across validation protocols. Historical populations were selected '
        'with older models and measure adaptive development, not prospective performance.')
    REPORT.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
