"""Compare challenger win rates only against witnesses that proposed the same reversal."""
import json

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, data
from conditional_challenger_confidence_n29 import load_scores
from paired_view_interactions_n28 import matrices
from tilted_learning_paths_n29 import split_test


def wins(distance, groups, success):
    order = np.argsort(distance, axis=1, kind='stable')
    values = []
    for rr, dd in zip(order, distance):
        eligible = rr[np.isfinite(dd[rr])]
        _, positions = np.unique(groups[eligible], return_index=True)
        neighbors = eligible[np.sort(positions)[:18]]
        # Shrink small neighborhoods toward the same skeptical prior for every model.
        values.append((3 + success[neighbors].sum()) / (8 + len(neighbors)))
    return np.array(values)


def run():
    frame, y, g, ids, folds, confidence, parent, masks, _ = data()
    n = len(y)
    groups = frame.PassengerId.str[:4].to_numpy()
    views = matrices(frame)
    x = np.column_stack([v / v.std(0).clip(.35) / np.sqrt(v.shape[1]) for v in views])
    saved, report = {}, {}
    for tag, fold in folds.items():
        b = parent[tag]
        wrong = b[:n] != y
        profile = load_scores('latent_travel_profile_trees', tag, ids, y)
        receipts = load_scores('successive_charge_subsets', tag, ids, y)
        pair = load_scores('paired_total_supervision', tag, ids, y)
        directions = np.c_[profile[:,1,2]-profile[:,0,2], receipts[:,0]+receipts[:,2::2].sum(1), pair[:,2]]
        signed = directions * np.where(b, -1., 1.)[:,None]
        stats = np.c_[confidence, signed.clip(-8,8), np.logaddexp(profile[:,0,2],profile[:,1,2])]
        stats = stats / stats.std(0).clip(.25)
        supports = signed > 0
        tf = split_test(groups[n:], tag, g, fold)
        rates = np.full((len(frame),3,2), .375)
        for k in range(8):
            hold = np.flatnonzero(fold == k)
            query = np.r_[hold, n+np.flatnonzero(tf == k)]
            for j in range(3):
                for label in [False,True]:
                    ref = hold[(b[hold] == label) & supports[hold,j] & masks[tag]['all'][hold]]
                    q = query[(b[query] == label) & supports[query,j]]
                    if not len(q) or not len(ref):
                        continue
                    for m, features in enumerate([x, stats]):
                        dist = cdist(features[q],features[ref])
                        dist[groups[q,None] == groups[ref]] = np.inf
                        rates[q,j,m] = wins(dist, g[ref], wrong[ref])
        supported = (rates > .5).all(axis=2) & supports
        rules = {'any': supported.any(1), 'two': supported.sum(1) >= 2,
                 'density_tree': supported[:,0], 'charge_levels': supported[:,1], 'pair': supported[:,2]}
        result = {}
        for key, flag in rules.items():
            result[key] = {s: count(flag[:n],mask,wrong) for s,mask in masks[tag].items()}
            result[key]['test'] = int(flag[n:].sum())
        saved[tag] = rates
        report[tag] = result
        print(tag, [(key, v['all'], v['hard']) for key,v in result.items()],flush=True)
    out = ART / 'nov29_local_challenger_win_rates'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'aligned.npz',ids=ids,y=y,**saved)
    (ROOT/'reports/nov23_matched_learning_curve/local_challenger_win_rates.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
