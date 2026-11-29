"""Compare genuine neighboring cabin manifests to a location-permuted control."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, FEES, count, tree
from complementary_error_coverage_n29 import votes
from continuous_bill_constraints_n29 import features
from coupled_service_champion_n29 import data


def neighborhood(frame, shuffle):
    cabin = frame.Cabin.str.split('/', expand=True)
    deck, side = cabin[0].fillna('?').to_numpy(), cabin[2].fillna('?').to_numpy()
    number = pd.to_numeric(cabin[1]).to_numpy()
    order = frame.PassengerId.str[:4].to_numpy()
    charges = frame[FEES].fillna(0).to_numpy()
    obs = np.column_stack([np.log1p(charges), charges > 0, frame.CryoSleep.eq(True),
                           frame.HomePlanet.eq('Europa'), frame.Age.lt(13)])
    result = np.full((len(frame), 4, obs.shape[1] + 1), np.nan)
    rng = np.random.default_rng(29116)
    for level in np.unique(deck):
        if level == '?':
            continue
        for face in ('P', 'S'):
            same = np.flatnonzero((deck == level) & (side == face))
            opposite = np.flatnonzero((deck == level) & (side != face) & (side != '?'))
            for orientation, candidates in enumerate([same, opposite]):
                # Shuffle the location of whole cabins within each comparison lane.
                positions = number[candidates]
                if shuffle:
                    unique, inv = np.unique(positions, return_inverse=True)
                    positions = rng.permutation(unique)[inv]
                idx = np.argsort(positions)
                positions, people = positions[idx], candidates[idx]
                for scale, radius in enumerate([3, 15]):
                    bounds = zip(np.searchsorted(positions, number[same] - radius),
                                 np.searchsorted(positions, number[same] + radius, side='right'), strict=True)
                    slot = orientation * 2 + scale
                    for person, (a, b) in zip(same, bounds, strict=True):
                        neighbors = people[a:b]
                        # Exclude the focal order and its actual cabin in both experiments.
                        eligible = order[neighbors] != order[person]
                        if orientation == 0:
                            eligible &= number[neighbors] != number[person]
                        neighbors = neighbors[eligible]
                        result[person, slot, -1] = len(neighbors)
                        if len(neighbors):
                            result[person, slot, :-1] = obs[neighbors].mean(0)
    return result.reshape(len(frame), -1)


def run():
    frame, y, groups, ids, folds, conf, parent, masks, _ = data()
    n = len(y)
    x, _ = features(frame)
    here = neighborhood(frame, False)
    control = neighborhood(frame, True)
    cache, results = {}, {}
    for tag, fold in folds.items():
        z = np.empty((len(frame), 3))
        for k in range(9):
            t = np.flatnonzero(fold != k)
            q = np.flatnonzero(fold == k) if k < 8 else np.arange(n, len(frame))
            if tag == 'ordered' and k == 8:
                z[q] = cache['random'][q]
                continue
            assert not np.isin(groups[t], frame.PassengerId.iloc[q].str[:4]).any()
            for j, design in enumerate([x, np.c_[x, here], np.c_[x, control]]):
                z[q, j] = tree().fit(design[t], y[t]).predict(design[q], raw_score=True)
        cache[tag] = z
        b = parent[tag]
        wrong = b[:n] != y
        short = ~votes(tag, ids, y, b).any(1)[:n] & masks[tag]['hard']
        scope = dict(masks[tag], previously_unreached=short)
        ordinary, real, shuffled = (z * np.where(b, -1, 1)[:, None]).T
        policies = dict(real=real > 0, shuffled=shuffled > 0,
                        real_changes_decision=(real > 0) & (ordinary <= 0) & (shuffled <= 0),
                        real_increment=(real > 0) & (real - ordinary > conf) & (real - shuffled > conf))
        results[tag] = {}
        for key, selected in policies.items():
            row = {s: count(selected[:n], m, wrong) for s, m in scope.items()}
            row['test_rows'] = int(selected[n:].sum())
            results[tag][key] = row
        print(tag, [(s, p['all'], p['previously_unreached']) for s, p in results[tag].items()], flush=True)
    dst = ART / 'nov29_neighboring_cabin_manifest'
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst / 'aligned.npz', ids=ids, y=y, **cache)
    (ROOT / 'reports/nov23_matched_learning_curve/neighboring_cabin_manifest.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    with threadpool_limits(2):
        run()
