"""Require independent neighboring orders to reproduce a proposed location correction."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from complementary_error_coverage_n29 import load, votes
from continuous_bill_constraints_n29 import features
from coupled_service_champion_n29 import data


def exposures(frame):
    cabin = frame.Cabin.str.split('/', expand=True)
    lane = (cabin[0] + cabin[2]).fillna('?').to_numpy()
    berth = pd.to_numeric(cabin[1]).to_numpy()
    groups = frame.PassengerId.str[:4].to_numpy()
    unique, inverse = np.unique(groups, return_inverse=True)
    halves = np.random.default_rng(4847).integers(2, size=len(unique))[inverse]
    fees = frame[FEES].fillna(0).to_numpy()
    obs = np.c_[fees > 0, np.log1p(fees), frame.CryoSleep.eq(True),
                frame.HomePlanet.eq('Europa'), frame.Age.fillna(28)/35]
    width = obs.shape[1] + 1
    result = np.full((2, len(frame), 3, width), np.nan)
    for key in np.unique(lane):
        if key == '?':
            continue
        members = np.flatnonzero(lane == key)
        for half in range(2):
            donors = members[halves[members] == half]
            donors = donors[np.argsort(berth[donors])]
            for scale, radius in enumerate([3, 10, 30]):
                bounds = zip(np.searchsorted(berth[donors], berth[members] - radius),
                             np.searchsorted(berth[donors], berth[members] + radius, side='right'), strict=True)
                for p, (a, b) in zip(members, bounds, strict=True):
                    at = donors[a:b]
                    at = at[(groups[at] != groups[p]) & (berth[at] != berth[p])]
                    result[half, p, scale, -1] = len(at)
                    if len(at):
                        result[half, p, scale, :-1] = obs[at].mean(0)
    return result.reshape(2, len(frame), -1)


def fit(x, blocks, y, t, q):
    scores = []
    for block in blocks:
        design = np.c_[x, block]
        scores.append(tree().fit(design[t], y[t]).predict(design[q], raw_score=True))
    return np.column_stack(scores)


def decisions(raw, old, parent, confidence):
    sign = np.where(parent, -1., 1.)
    pair = raw * sign[:, None]
    ordinary, full, shuffled = (old * sign[:, None]).T
    independent = (pair > 0).all(1)
    actual = independent & (full > 0)
    return dict(both_halves=independent, three_actual_maps=actual,
                actual_only=actual & (ordinary <= 0) & (shuffled <= 0),
                replicated_shift=actual & (pair.min(1) - ordinary > confidence) & (pair.min(1) - shuffled > confidence))


def run():
    f, y, g, ids, folds, conf, base, masks, _ = data()
    n = len(y)
    x, _ = features(f)
    blocks = exposures(f)
    cache, report = {}, {}
    for tag, fold in folds.items():
        raw = np.empty((len(f), 2))
        for k in range(9):
            t = np.flatnonzero(fold != k)
            q = np.flatnonzero(fold == k) if k < 8 else np.arange(n, len(f))
            assert not np.isin(g[t], f.PassengerId.iloc[q].str[:4]).any()
            if tag == 'ordered' and k == 8:
                raw[q] = cache['random'][q]
            else:
                raw[q] = fit(x, blocks, y, t, q)
        cache[tag] = raw
        b = base[tag]
        old = load('neighboring_cabin_manifest', tag, ids, y)
        missed = masks[tag]['hard'] & ~votes(tag, ids, y, b)[:n].any(1)
        pop = dict(masks[tag], previously_unreached=missed)
        rows = {}
        for name, flag in decisions(raw, old, b, conf).items():
            row = {s: count(flag[:n], mask, b[:n] != y) for s, mask in pop.items()}
            row['test'] = int(flag[n:].sum())
            rows[name] = row
        report[tag] = rows
        print(tag, [(k, r['all'], r['previously_unreached'], r['test']) for k, r in rows.items()], flush=True)
    path = ART/'nov29_split_neighbor_exposure'
    path.mkdir(exist_ok=True)
    np.savez_compressed(path/'aligned.npz', ids=ids, y=y, **cache)
    (ROOT/'reports/nov23_matched_learning_curve/split_neighbor_exposure.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    with threadpool_limits(2):
        run()
