"""Test whether the same billing pattern carries different outcome evidence across age groups."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from complementary_error_coverage_n29 import votes
from coupled_service_champion_n29 import data
from coupled_service_families_n29 import design


def contexts(frame):
    cabin = frame.Cabin.str.split('/', expand=True)
    registry = frame[['HomePlanet', 'Destination', 'CryoSleep', 'VIP']].copy()
    registry['Deck'], registry['Side'] = cabin[0], cabin[2]
    columns = pd.get_dummies(registry.astype('string').fillna('?'), dtype=float)
    group = frame.PassengerId.str[:4]
    return np.c_[columns, pd.to_numeric(cabin[1]).fillna(-1), group.map(group.value_counts()),
                 frame[FEES].isna()], frame.Age.to_numpy(), design(frame)[1]


def fit(x, age, bill, y, t, q):
    baseline = tree().fit(x[t], y[t]).predict(x[q], raw_score=True)
    estimates = []
    for edges in ([13, 18, 30, 50], np.nanquantile(age[t], [.2, .5, .8])):
        band = np.where(np.isfinite(age), np.digitize(age, edges), len(edges)+1)
        label = 4 * band + bill
        width = 4 * (len(edges) + 2)
        model = tree().fit(np.c_[x[t], y[t]], label[t])
        odds = []
        for cls in (0, 1):
            # Add a small label-neutral pooled frequency to both hypotheses.
            pooled = np.bincount(label[t], minlength=width) + .5
            p = np.tile(.02 * pooled / pooled.sum(), (len(q), 1))
            p[:, model.classes_] += .98 * model.predict_proba(np.c_[x[q], np.full(len(q), cls)])
            joint = p.reshape(len(q), -1, 4)
            i = np.arange(len(q))
            mass = joint[i, band[q], bill[q]]
            separate = joint.sum(2)[i, band[q]] * joint.sum(1)[i, bill[q]]
            odds.append(np.log(np.column_stack([mass, separate])))
        ll = odds[1] - odds[0]
        estimates.append(np.column_stack([baseline + ll[:, 0], ll[:, 0]-ll[:, 1], baseline]))
    return np.stack(estimates, axis=1)


def policies(raw, b, confidence, bill):
    signed = raw * np.where(b, -1., 1.)[:, None, None]
    joint, increase, prior = [signed[:, :, i] for i in range(3)]
    both = ((joint > 0) & (increase > confidence[:, None])).all(1)
    return dict(either=((joint > 0) & (increase > confidence[:, None])).any(1),
                both=both, prior_confirmed=both & (prior > 0).all(1),
                paid=both & (bill > 0), no_positive=both & (bill == 0))


def run():
    frame, y, g, ids, folds, conf, parent, masks, _ = data()
    n = len(y)
    x, age, bill = contexts(frame)
    cache, result = {}, {}
    for tag, fold in folds.items():
        raw = np.empty((len(frame), 2, 3))
        for k in range(9):
            t = np.flatnonzero(fold != k)
            q = np.flatnonzero(fold == k) if k < 8 else np.arange(n, len(frame))
            assert not np.isin(g[t], frame.PassengerId.iloc[q].str[:4]).any()
            if k == 8 and tag == 'ordered':
                raw[q] = cache['random'][q]
            else:
                raw[q] = fit(x, age, bill, y, t, q)
        cache[tag] = raw
        b = parent[tag]
        scopes = dict(masks[tag], previously_unreached=masks[tag]['hard'] & ~votes(tag, ids, y, b)[:n].any(1))
        rows = {}
        for name, flag in policies(raw, b, conf, bill).items():
            row = {s: count(flag[:n], mask, b[:n] != y) for s, mask in scopes.items()}
            row['test'] = int(flag[n:].sum())
            rows[name] = row
        result[tag] = rows
        print(tag, [(s,r['all'],r['previously_unreached'],r['test']) for s,r in rows.items()], flush=True)
    dst = ART/'nov29_age_conditioned_service_mix'
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst/'aligned.npz', ids=ids, y=y, **cache)
    (ROOT/'reports/nov23_matched_learning_curve/age_conditioned_service_mix.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    with threadpool_limits(2):
        run()
