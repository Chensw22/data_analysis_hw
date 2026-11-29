"""Learn when interpolation and real cabin exposure improve on their nearest and shuffled controls."""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from complementary_error_coverage_n29 import load, votes
from coupled_service_champion_n29 import data


def design(tag, ids, y, b, conf, solo, paid):
    hull = load('class_local_simplex', tag, ids, y)
    old = load('neighboring_cabin_manifest', tag, ids, y)
    split = load('split_neighbor_exposure', tag, ids, y)
    sign = np.where(b, -1., 1.)
    near, avg, interp = (hull.mean(1).clip(-8, 8) * sign[:, None]).T
    plain, loc, shuffled = (old * sign[:, None]).T
    halves = split * sign[:, None]
    context = np.c_[conf.clip(max=4), b, solo, paid, b*paid, b*solo, conf.clip(max=1)]
    controls = np.c_[context, near, avg, plain, shuffled]
    for_added = np.c_[interp, interp-near, loc, loc-shuffled, halves.min(1), halves.mean(1)-plain]
    # The signed directions and availability of actual bills can change the value of evidence.
    enhanced = np.c_[controls, for_added, for_added*b[:, None], for_added*paid[:, None]]
    source = np.c_[interp > 0, loc > 0, halves.min(1) > 0]
    return [context, controls, enhanced], source


def run():
    frame, y, group, ids, folds, conf, base, masks, solo = data()
    n = len(y)
    paid = frame[FEES].gt(0).any(axis=1).to_numpy()
    cache, report = {}, {}
    for tag, fold in folds.items():
        b = base[tag]
        wrong = b[:n] != y
        known = masks[tag]['all']
        designs, source = design(tag, ids, y, b, conf, solo, paid)
        score = np.zeros((len(frame), 3))
        # Each calibration uses orders from the same outer holdout as its query.
        # Thus features in its training rows were built without the query labels.
        for k in range(8):
            held = np.flatnonzero(fold == k)
            orders = np.unique(group[held])
            if tag == 'random':
                orders = np.random.default_rng(29407+k).permutation(orders)
            for block in np.array_split(orders, 4):
                check = np.isin(group[held], block)
                t = held[~check & known[held]]
                q = held[check]
                for j, x in enumerate(designs):
                    scaler = StandardScaler().fit(x[t])
                    model = LogisticRegression(C=.025, solver='lbfgs', max_iter=300)
                    model.fit(scaler.transform(x[t]), wrong[t])
                    score[q, j] = model.decision_function(scaler.transform(x[q]))
                    score[n:, j] += model.decision_function(scaler.transform(x[n:])) / 32
        cache[tag] = score
        ctx, ctl, full = score.T
        active = source.any(1)
        rules = dict(controls=ctl > 0, enriched=full > 0,
                     new=(full > 0) & (ctl <= 0) & active, independent=(full > 0) & (ctl <= 0) & source.all(1),
                     context_gain=(full > 0) & (ctx <= 0) & active)
        scopes = dict(masks[tag], previously_unreached=masks[tag]['hard'] & ~votes(tag, ids, y, b)[:n].any(1))
        rows = {}
        for name, flag in rules.items():
            row = {s: count(flag[:n], mask, wrong) for s, mask in scopes.items()}
            row['test'] = int(flag[n:].sum())
            rows[name] = row
        report[tag] = rows
        print(tag, [(k, r['all'], r['previously_unreached'], r['test']) for k, r in rows.items()], flush=True)
    dst = ART/'nov29_combine_geometry_and_cabin'
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst/'aligned.npz', ids=ids, y=y, **cache)
    (ROOT/'reports/nov23_matched_learning_curve/combine_geometry_and_cabin.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
