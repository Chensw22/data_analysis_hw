"""Test if limiting each donor's influence helps transfer its unexpected outcome to similar passengers."""
import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from five_scored_releases_d01 import load
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from replicate_common_manifest_twins_n30 import allocations
from tabicl_pair_evidence_n30 import TAGS

OUT = ART/'dec01_balanced_passenger_transport'
REPORT = ROOT/'reports/nov23_matched_learning_curve/balanced_passenger_transport_d01.json'


def transfer(anchor_x, query_x, values):
    # Sparse local similarities plus a small uniform background allow all donors
    # to participate even when none of the queries has them among its neighbours.
    distance, ix = NearestNeighbors(n_neighbors=min(48,len(anchor_x)), algorithm='brute').fit(
        anchor_x).kneighbors(query_x)
    width = np.maximum(distance[:, 12:13], .15)
    affinity = np.exp(-2*(distance/width)**2)
    affinity /= affinity.sum(axis=1,keepdims=True)
    rows, cols = len(query_x),len(anchor_x)
    kernel = csr_matrix((affinity.ravel(),(np.repeat(np.arange(rows),ix.shape[1]),ix.ravel())),shape=(rows,cols))
    transpose = kernel.T.tocsr()
    background = .02/cols
    def forward(v):
        return kernel @ v + background * v.sum(axis=0)
    def backward(v):
        return transpose @ v + background * v.sum(axis=0)
    local = forward(values) / forward(np.ones(cols))[:,None]
    col = np.ones(cols)
    for step in range(250):
        row = 1 / forward(col)
        mass = col * backward(row)
        deviation = np.max(np.abs(mass * cols / rows - 1))
        if deviation < 1.e-5:
            break
        col *= (rows / cols) / mass
    assert deviation < 1.e-4
    constrained = row[:,None] * forward(col[:,None] * values)
    np.testing.assert_allclose(row * forward(col), 1, atol=1.e-8)
    return local, constrained, deviation


def score_fold(x, views, y, group, train, query):
    estimates = []
    deviation = 0.
    for grow, donors in GroupKFold(2, shuffle=True, random_state=40301).split(train,groups=group[train]):
        pilot, bank = train[grow],train[donors]
        assert not np.isin(group[pilot],group[bank]).any() and not np.isin(group[train],group[query]).any()
        model = boost().fit(x[pilot], y[pilot])
        packet = np.r_[bank, query]
        logits = model.predict(x[packet], raw_score=True)
        probs = expit(logits)
        metric = []
        for view in views:
            sd = np.maximum(view[pilot].std(0), .15)
            metric.append(np.clip((view[packet] - view[pilot].mean(0))/sd,-4,4) / np.sqrt(view.shape[1]))
        design = np.column_stack([*metric, logits])
        m = len(bank)
        targets = np.column_stack((y[bank], y[bank] - probs[:m]))
        local, balanced, err = transfer(design[:m],design[m:],targets)
        deviation = max(deviation,err)
        estimates.append(np.column_stack((probs[m:],local[:,0],balanced[:,0],
                                          probs[m:]+local[:,1],probs[m:]+balanced[:,1])))
    return np.mean(estimates,axis=0).clip(.001,.999), deviation


def main():
    ids,y,b,known,later,agree,hard = load()
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')], ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId.to_numpy(str))
    views = matrices(frame)
    x = np.column_stack(views)
    g = frame.PassengerId.str[:4].to_numpy()
    n = len(y)
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        conf = a['conf']
    OUT.mkdir(exist_ok=True)
    rates,plans = {},{}
    for tag in TAGS:
        p = np.full((len(ids),5),np.nan)
        errors = []
        for k,(train,q) in enumerate(allocations(tag,ids,y,g)):
            p[q],err = score_fold(x,views,y,g,train,q)
            errors.append(err)
        assert np.isfinite(p).all()
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,p=p)
        opposite = ((p >= .5) != b[:,None]).T
        pilot, local, balanced, local_res, balanced_res = opposite
        margin = logit(p) * np.where(b,-1,1)[:,None]
        increment = margin[:,4] - margin[:,0]
        plans[tag] = dict(balanced=balanced, residual=balanced_res,
                          new_from_balance=balanced_res & ~local_res & ~pilot,
                          corroborated=balanced & balanced_res & ~pilot,
                          increment=balanced_res & (increment > conf))
        rates[tag] = dict(accuracy=np.mean((p[:n] >= .5) == y[:,None],axis=0).tolist(),
                          max_donor_marginal_relative_error=max(errors))
        print(tag,rates[tag],flush=True)
    fits = list(plans.values())
    plans['majority'] = {k:np.stack([s[k] for s in fits]).sum(0) >= 2 for k in fits[0]}
    def stats(mask):
        return dict(all=count(mask[:n],known,y!=b[:n]),later=count(mask[:n],later,y!=b[:n]),
                    test=int(mask[n:].sum()))
    areas = dict(all=np.ones(len(ids),bool),five=agree,five_plus_nine=hard)
    results = {tag:{k:{area:stats(mask & subset) for area,subset in areas.items()} for k,mask in votes.items()}
               for tag,votes in plans.items()}
    results.update(native=rates,columns=['pilot','local','balanced','local_residual','balanced_residual'],
                   method='Two-way split of training bookings into a pilot and labelled donors. Equal total '
                   'influence per donor under entropic transport vs the identical unrestricted query kernel. '
                   'Predict either the observed labels or residuals around the pilot probabilities. Test rows '
                   'participate only with features. The five official releases are historical selected references.')
    REPORT.write_text(json.dumps(results,indent=2)+'\n')
    print(results['majority'],flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        main()
