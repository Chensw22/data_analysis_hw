"""Learn from nearby opposite-outcome passengers, controlling both endpoint frequencies."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from five_scored_releases_d01 import load
from overlap_manifest_error_repairs_d01 import OUT as HISTORY
from paired_view_interactions_n28 import matrices

OUT = ART/'dec01_rank_local_opposite_passengers'
REPORT = ROOT/'reports/nov23_matched_learning_curve/rank_local_opposite_passengers_d01.json'


def edges(metric, y, booking):
    positive = []
    negative = []
    for outcome in (True, False):
        ask = np.flatnonzero(y == outcome)
        pool = np.flatnonzero(y != outcome)
        # More than the maximum number of passengers in one order, plus four independent candidates.
        neighbors = NearestNeighbors(n_neighbors=24,algorithm='kd_tree').fit(metric[pool])
        found = pool[neighbors.kneighbors(metric[ask], return_distance=False)]
        for a, candidates in zip(ask,found,strict=True):
            other = candidates[booking[candidates]!=booking[a]]
            _, first = np.unique(booking[other], return_index=True)
            other = other[np.sort(first)[:4]]
            if not len(other):
                continue
            pos,neg = (np.repeat(a,len(other)),other) if outcome else (other,np.repeat(a,len(other)))
            positive.extend(pos)
            negative.extend(neg)
    return np.asarray(positive),np.asarray(negative)


def permute_pairs(pos, neg, booking, seed):
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(neg)
    # Occupancy is sparse. Swapping offending endpoints preserves the negative degree sequence.
    for j in np.flatnonzero(booking[pos]==booking[shuffled]):
        if booking[pos[j]] == booking[shuffled[j]]:
            candidates = np.flatnonzero((booking[pos]!=booking[shuffled[j]]) &
                                        (booking[shuffled]!=booking[pos[j]]))
            k = rng.choice(candidates)
            shuffled[j],shuffled[k] = shuffled[k],shuffled[j]
    assert np.all(booking[pos] != booking[shuffled])
    np.testing.assert_array_equal(np.sort(shuffled),np.sort(neg))
    return shuffled


def derivatives(scores, y, pos, neg, comparisons=None):
    p = expit(scores)
    gradient = p - y
    curvature = p*(1-p)
    if len(pos):
        violation = expit(scores[neg]-scores[pos])
        weight = len(y)/(len(pos) if comparisons is None else comparisons)
        gradient += weight*(np.bincount(neg,violation,len(y))-np.bincount(pos,violation,len(y)))
        # Twice the diagonal of the pair Hessian bounds its full graph Laplacian.
        h = 2*weight*violation*(1-violation)
        curvature += np.bincount(pos,h,len(y)) + np.bincount(neg,h,len(y))
    return gradient,curvature


def fit(dataset, x, pos, neg, comparisons=None):
    def objective(pred, data):
        return derivatives(pred,data.get_label(),pos,neg,comparisons)
    params = dict(objective=objective,verbosity=-1,num_leaves=13,min_data_in_leaf=40,
                  learning_rate=.065,lambda_l2=4,num_threads=1,deterministic=True,force_col_wise=True)
    return lgb.train(params,dataset,num_boost_round=100).predict(x,raw_score=True,num_threads=1)


def run():
    ids,y,parent,known,later,_,_ = load()
    n = len(y)
    f = pd.concat([pd.read_csv(ROOT/'data/raw'/file) for file in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(f.PassengerId.to_numpy(str),ids)
    with np.load(HISTORY/'aligned.npz') as a:
        for key,val in [('ids',ids),('y',y),('parent',parent)]:
            np.testing.assert_array_equal(a[key],val)
        uncorrected = a['uncovered']
    views = matrices(f)
    x = np.column_stack(views)
    booking = f.PassengerId.str[:4].to_numpy()
    charges = f[FEES].gt(0).to_numpy()
    areas = dict(all=np.ones(len(ids),bool), uncorrected=uncorrected,
                 zero=uncorrected & ~charges.any(1) & parent,
                 mixed=uncorrected & charges[:,[1,2]].any(1) & charges[:,[0,3,4]].any(1) & ~parent)
    def stats(rule):
        wrong = parent[:n]!=y
        return {tag:dict(**count(rule[:n],m[:n]&known,wrong), later=count(rule[:n],m[:n]&later,wrong),
                         test=int((m[n:]&rule[n:]).sum())) for tag,m in areas.items()}
    partitions = {}
    plans = []
    OUT.mkdir(exist_ok=True)
    for step,tag in enumerate(('d01-near-15233','d01-near-88721','contiguous')):
        order,ranks = np.unique(booking,return_inverse=True)
        fold = np.minimum(4,5*ranks//len(order)) if tag=='contiguous' else allocation(booking,tag,5)
        scores = np.full((len(ids),3),np.nan)
        for k in range(5):
            t = np.flatnonzero(fold[:n]!=k)
            q = np.flatnonzero(fold==k)
            assert not np.isin(booking[t],booking[q]).any()
            # Similarity is fitted without the outcomes: all four manifest views have equal total scale.
            metric = np.column_stack([((v[t]-v[t].mean(0))/np.maximum(.15,v[t].std(0))).clip(-4,4)
                                      /np.sqrt(v.shape[1]) for v in views])
            pos,neg = edges(metric,y[t],booking[t])
            shuffled = permute_pairs(pos,neg,booking[t],82119+step*5+k)
            assert y[t[pos]].all() and not y[t[neg]].any()
            bank = lgb.Dataset(x[t],y[t].astype(float),free_raw_data=False,params=dict(feature_pre_filter=False))
            for j,(left,right) in enumerate(((pos[:0],neg[:0]),(pos,neg),(pos,shuffled))):
                scores[q,j] = fit(bank,x[q],left,right)
        assert np.isfinite(scores).all()
        votes = scores>=0
        plain,real,fake = (votes!=parent[:,None]).T
        rules = dict(local_pair_only=real & ~fake & ~plain, changes_plain=real & ~plain,
                     local_pair_all=real, pair_agreement=real & fake & ~plain)
        plans.append(rules)
        partitions[tag] = dict(correct=(votes[:n]==y[:,None]).sum(0).tolist(),
                brier=np.square(expit(scores[:n])-y[:,None]).mean(0).tolist(),
                changes={z:stats(v) for z,v in rules.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=scores,fold=fold)
        print(tag,partitions[tag]['correct'],flush=True)
    repeated = {k:stats(np.stack([p[k] for p in plans]).sum(0)>=2) for k in plans[0]}
    REPORT.write_text(json.dumps(dict(partitions=partitions,replicated=repeated,
                 columns=['binary','binary_plus_local_pairs','binary_plus_rewired_pairs'],
                 method='Every training passenger proposes up to four nearby opposite-outcome bookings. '
                 'Fit binary cross-entropy plus one unit of opposite-pair ranking loss per passenger. '
                 'Control rewiring preserves the number of times each positive and negative passenger appears. '
                 'All three models use the same boosted-tree capacity and regularization.'),indent=2)+'\n')
    print(repeated,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
