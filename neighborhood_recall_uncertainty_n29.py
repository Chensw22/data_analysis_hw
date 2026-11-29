"""Quantify how much common-error retrieval changes after allowing for ties and booking variation."""
import json

import numpy as np

from age_hazard_evidence_n29 import ROOT, data
from conditional_challenger_confidence_n29 import load_scores


def fraction_at_budget(scores, wrong, weight, budget):
    levels, inv = np.unique(scores, return_inverse=True)
    size = np.bincount(inv, weights=weight, minlength=len(levels))[::-1]
    errors = np.bincount(inv, weights=weight*wrong, minlength=len(levels))[::-1]
    cut = np.searchsorted(np.cumsum(size), budget)
    remaining = budget - size[:cut].sum()
    return float(errors[:cut].sum() + remaining*errors[cut]/size[cut])


def run():
    _,y,g,ids,folds,_,parent,masks,_ = data()
    result = {}
    for tag in folds:
        selection = masks[tag]['hard']
        scores = load_scores('matched_error_neighborhoods',tag,ids,y)[:len(y)][selection].mean(axis=2)
        wrong = parent[tag][:len(y)][selection]!=y[selection]
        groups, inv = np.unique(g[selection],return_inverse=True)
        rng = np.random.default_rng(29231)
        def compare(w):
            k = int(np.ceil(w.sum()/10))
            return np.array([fraction_at_budget(scores[:,col],wrong,w,k) for col in [0,2]])
        point = compare(np.ones(len(inv)))
        draws = []
        for _ in range(1000):
            freq = np.bincount(rng.integers(len(groups),size=len(groups)),minlength=len(groups))
            counts = compare(freq[inv])
            draws.append(counts[1]-counts[0])
        result[tag] = dict(expected_errors_tie_averaged=point.tolist(),net=float(point[1]-point[0]),
                           paired_booking_interval=np.quantile(draws,[.025,.975]).tolist(),
                           conditional_on_fitted_scores=True)
        print(tag,result[tag],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/neighborhood_recall_uncertainty.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    run()
