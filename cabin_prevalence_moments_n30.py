"""Estimate cabin-zone outcome proportions from observed receipt and manifest moments."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count, tree
from paired_view_interactions_n28 import matrices
from three_tied_releases_n30 import data


OUT = ART / 'nov30_cabin_prevalence_moments'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/cabin_prevalence_moments_n30.json'


def design(frame):
    cabin = frame.Cabin.str.split('/', expand=True)
    deck = cabin[0].fillna('?')
    side = cabin[2].fillna('?')
    booking = frame.PassengerId.str[:4]
    number = pd.to_numeric(cabin[1]).fillna(booking.astype(int))
    quartile = np.minimum(3, (4 * number.groupby(deck).rank(pct=True)).astype(int))
    sleep = frame.CryoSleep.astype('string').fillna('?')
    parent = (deck + '_' + sleep).to_numpy(str)
    cell = (deck + '_' + sleep + '_' + side + '_' + quartile.astype(str)).to_numpy(str)
    def bills(names):
        table = frame[names]
        return np.column_stack([table.isna(), table.gt(0), table.gt(500), table.gt(1200),
                                np.log1p(table.fillna(0)).to_numpy() / 6])
    registration = np.column_stack([pd.get_dummies(frame[['VIP', 'Destination', 'HomePlanet']].astype('string').fillna('?')),
                                    booking.map(booking.value_counts()).gt(1), booking.map(booking.value_counts()).gt(3),
                                    frame.Age.isna(), frame.Age.lt(13), frame.Age.ge(35), frame.Age.ge(55)])
    return (parent, cell, booking.to_numpy(str),
            [bills(['RoomService', 'Spa', 'VRDeck']), bills(['FoodCourt', 'ShoppingMall']), registration.astype(float)])


def prevalence(x, y, support, local, members, requested, booking, prior):
    # Fisher's direction maps the two source class means to 0 and 1.
    # Its finite target mean identifies the target prevalence when class means transfer.
    if len(support) < 30 or np.unique(y[support]).size < 2 or not len(local):
        return np.repeat(prior, len(requested))
    values = x[support]
    mu0 = values[~y[support]].mean(0)
    mu1 = values[y[support]].mean(0)
    difference = mu1 - mu0
    covariance = np.atleast_2d(np.cov(values - np.where(y[support, None], mu1, mu0), rowvar=False))
    coef = np.linalg.solve(covariance + .03 * np.eye(len(difference)), difference)
    separation = difference @ coef
    if separation < 1.e-6:
        return np.repeat(prior, len(requested))
    coef /= separation
    projected = (x[members] - mu0) @ coef
    group_ids, inverse = np.unique(booking[members], return_inverse=True)
    lookup = np.searchsorted(group_ids, booking[requested])
    np.testing.assert_array_equal(group_ids[lookup], booking[requested])
    left = len(members) - np.bincount(inverse)[lookup]
    other = (projected.sum() - np.bincount(inverse, projected)[lookup]) / np.maximum(1, left)
    # Remove the projection bias measured in labelled orders in the same zone.
    # Discount large sampling variance or low separation relative to the label prevalence.
    delta = other - ((x[local] - mu0) @ coef).mean()
    variance = .25 + 1. / separation
    variance_diff = variance * (1. / np.maximum(1, left) + 1. / len(local))
    reliability = .08 ** 2 / (.08 ** 2 + variance_diff)
    return np.clip(prior + np.where(left > 0, reliability * delta, 0.), .025, .975)


def predict(x, design, y, t, q):
    parent, cell, booking, views = design
    target = np.ones(len(x), bool)
    target[t] = False
    assert not np.isin(booking[t], booking[q]).any()
    direct = tree().fit(x[t], y[t]).predict(x[q], raw_score=True)
    result = np.empty((len(q), 5))
    result[:, 0] = direct
    for key in np.unique(cell[q]):
        slots = np.flatnonzero(cell[q] == key)
        requested = q[slots]
        same_parent = parent[t] == parent[requested[0]]
        in_cell = cell[t] == key
        support = t[same_parent & ~in_cell]
        local = t[in_cell]
        pooled = (y[support].sum() + 2.) / (len(support) + 4.) if len(support) else y[t].mean()
        prior = (y[local].sum() + 18 * pooled) / (len(local) + 18)
        members = np.flatnonzero(target & (cell == key))
        result[slots, 1] = prior
        for j, view in enumerate(views):
            result[slots, 2 + j] = prevalence(view, y, support, local, members, requested, booking, prior)
    assert np.isfinite(result).all()
    return result


def rules(scores, ref, confidence, eligible):
    direct, prior, *views = scores.T
    shifts = logit(np.array(views).clip(.001, .999)) - logit(prior.clip(.001, .999))
    median = np.median(shifts, axis=0)
    baseline = np.where(ref, confidence, -confidence)
    opp = lambda value: eligible & ((value >= 0) != ref)
    return dict(direct=opp(direct), adjusted_direct=opp(direct + median),
                change_due_to_prior=opp(direct + median) & ~opp(direct),
                shifted_parent=opp(baseline + median),
                confirmed_parent=opp(baseline + median) & opp(direct + median))


def run():
    frame, y, groups, ids, folds, confidence, base, masks, _, same = data()
    n = len(y)
    with np.load(ART / 'nov30_joint_booking_interactions' / 'aligned.npz') as z:
        for k, expected in [('ids', ids), ('y', y), ('fold', folds['random']), ('ordered_fold', folds['ordered'])]:
            np.testing.assert_array_equal(z[k], expected)
        blind = z['blind']
    x = np.column_stack(matrices(frame))
    des = design(frame)
    saved, flags, report = {}, {}, {}
    for tag, fold in folds.items():
        scores = np.empty((len(ids), 5))
        for k in range(9):
            q = np.flatnonzero(fold == k) if k < 8 else np.arange(n, len(ids))
            if k == 8 and tag == 'ordered':
                scores[q] = saved['random'][q]
            else:
                t = np.flatnonzero(fold != k)
                scores[q] = predict(x, des, y, t, q)
        saved[tag] = scores
        flags[tag] = rules(scores, base[tag], confidence, same[tag])
        wrong = base[tag][:n] != y
        scopes = dict(all=masks[tag]['all'], prior_six_unreached=blind[:n], new_orders=masks[tag]['new_orders'])
        results = {}
        for key, mask in flags[tag].items():
            results[key] = dict(validation={s:count(mask[:n], region, wrong) for s, region in scopes.items()},
                                test=int(mask[n:].sum()), test_unreached=int((mask[n:] & blind[n:]).sum()))
        # Directly check whether the inferred proportions are closer to observed held-out outcomes.
        table = pd.DataFrame(scores[:n, 1:], columns=['local_labels', 'amenities', 'commerce', 'manifest'])
        table['median_moments'] = table.iloc[:, 1:4].median(axis=1)
        table['actual'] = y.astype(float)
        stratum = table.groupby([fold, des[1][:n]])
        rates = stratum.mean()
        weights = stratum.size()
        err = rates.drop(columns='actual').sub(rates.actual, axis=0).abs()
        report[tag] = dict(rules=results, cohort_weighted_prevalence_mae=(err.mul(weights, axis=0).sum()/weights.sum()).to_dict(),
                           number_of_evaluated_cells=int(len(weights)),
                           scopes={s:dict(rows=int(v.sum()), errors=int((v & wrong).sum())) for s, v in scopes.items()})
        print(tag, results, flush=True)
    overlap = {}
    for key, r in flags['random'].items():
        v = r & flags['ordered'][key]
        overlap[key] = {s:count(v[:n], region, base['random'][:n] != y) for s, region in
                        [('all', masks['random']['all'] & masks['ordered']['all']), ('unreached', blind[:n])]}
    report['both_splits'] = overlap
    report['design'] = ('All three leaderboard releases must agree. Cells are deck × recorded sleep × side × within-deck cabin '
                        'quartile, with booking index proxy only when cabin number is missing. Source labelled orders use '
                        'the other cells on that deck and sleep status. Three Fisher moment estimates are calibrated on '
                        'separate local labelled orders, with target moments excluding each query booking and using only '
                        'unlabelled official test or held-out rows. Fixed primary rule is shifted_parent; direct and '
                        'adjusted_direct are controls. Six-model blind cohort is diagnostic only; no thresholds learned on it.')
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz', ids=ids, y=y, fold=folds['random'], ordered_fold=folds['ordered'], **saved)
    REPORT.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
