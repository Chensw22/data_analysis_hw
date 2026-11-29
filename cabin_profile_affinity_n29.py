"""Compare nearby passenger profiles with attainable matches elsewhere in the same cabin lane."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from complementary_error_coverage_n29 import load, votes
from coupled_service_champion_n29 import data


def affinity(frame):
    cabin = frame.Cabin.str.split('/', expand=True)
    groups = frame.PassengerId.str[:4].to_numpy()
    position = pd.to_numeric(cabin[1]).to_numpy()
    lane = cabin[0].fillna('?') + cabin[2].fillna('?')
    cat = frame[['HomePlanet', 'CryoSleep', 'Destination']].astype('string').fillna('?').to_numpy()
    age = frame.Age.to_numpy()
    amounts = frame[FEES].to_numpy()
    score = np.full((len(frame), 4), np.nan)
    for key in lane.unique():
        if '?' in key:
            continue
        people = np.flatnonzero(lane == key)
        for p in people:
            same = people[(groups[people] != groups[p]) & (position[people] != position[p])]
            near = np.abs(position[same] - position[p]) <= 15
            if not near.any() or near.all():
                continue
            comparable = (cat[p] != '?') & (cat[same] != '?')
            category = (comparable & (cat[same] != cat[p])).sum(1)
            age_known = np.isfinite(age[p]) & np.isfinite(age[same])
            age_gap = np.where(age_known, np.minimum(abs(age[same] - age[p]) / 30, 1.), 0.)
            visible = np.isfinite(amounts[p]) & np.isfinite(amounts[same])
            both = visible & (amounts[p] > 0) & (amounts[same] > 0)
            diff = abs(np.log1p(amounts[same]) - np.log1p(amounts[p]))
            bill_delta = np.where(both, np.minimum(diff / 3., 1.),
                                  visible & ((amounts[p] > 0) != (amounts[same] > 0)))
            reg = (category + age_gap) / np.maximum(comparable.sum(1) + age_known, 1)
            bills = bill_delta.sum(1) / visible.sum(1).clip(1)
            for j, distance in enumerate([reg, bills]):
                elsewhere = distance[~near]
                local = distance[near]
                score[p, 2*j] = elsewhere.mean() - local.mean()
                # Observable mass at a typical successful profile match for this particular passenger.
                cutoff = np.quantile(elsewhere, .25)
                score[p, 2*j+1] = (local <= cutoff).mean() - (elsewhere <= cutoff).mean()
    return score


def run():
    f, y, _, ids, folds, _, parent, masks, _ = data()
    n = len(y)
    score = affinity(f)
    typical = np.all(score[:, ::2] > 0, axis=1)
    matched = np.all(score[:, 1::2] > 0, axis=1)
    support = np.isfinite(score).all(1)
    result = {}
    for tag in folds:
        b = parent[tag]
        wrong = b[:n] != y
        plain, real, shuffled = (load('neighboring_cabin_manifest', tag, ids, y) * np.where(b, -1, 1)[:, None]).T
        change = (real > 0) & (plain <= 0) & (shuffled <= 0)
        pop = dict(masks[tag], unreached=masks[tag]['hard'] & ~votes(tag, ids, y, b)[:n].any(1))
        rules = dict(typical=typical, concentrated=matched, confirmed=typical & matched,
                     neither=support & ~typical & ~matched, missing_support=~support)
        result[tag] = {}
        for k, subset in rules.items():
            flag = change & subset
            row = {name: count(flag[:n], m, wrong) for name, m in pop.items()}
            row['test_changes'] = int(flag[n:].sum())
            result[tag][k] = row
        print(tag, [(k, z['all'], z['unreached'], z['test_changes']) for k, z in result[tag].items()], flush=True)
    dst = ART / 'nov29_cabin_profile_affinity'
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst / 'affinity.npz', ids=ids, score=score)
    (ROOT / 'reports/nov23_matched_learning_curve/cabin_profile_affinity.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    with threadpool_limits(2):
        run()
