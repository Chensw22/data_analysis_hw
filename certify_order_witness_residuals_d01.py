"""Test leave-booking-out stability of nearby residual evidence for the scored model."""
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT = ART / 'dec01_certify_order_witness_residuals'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/certify_order_witness_residuals_d01.json'
TAGS = ('witness-76109', 'witness-38543', 'contiguous')
SCORES = ('pilot', 'pooled', 'drop_booking_low', 'drop_booking_high', 'drop_era_low', 'drop_era_high',
          'shuffled')


def train_pilot(x, y, groups, train, query):
    scores = np.full(len(x), np.nan)
    for keep, held in GroupKFold(n_splits=3, shuffle=True, random_state=13387).split(train, groups=groups[train]):
        t, h = train[keep], train[held]
        assert not np.isin(groups[t], groups[h]).any()
        scores[h] = boost().fit(x[t], y[t]).predict(x[h], raw_score=True)
    scores[query] = boost().fit(x[train], y[train]).predict(x[query], raw_score=True)
    assert np.isfinite(scores[np.r_[train,query]]).all()
    return scores


def witness_delta(distance, order, eras, residual, variance, shuffle):
    rank = np.argsort(distance, kind='stable')
    _, distinct = np.unique(order[rank], return_index=True)
    selected = rank[np.sort(distinct)[:32]]
    distances = distance[selected]
    delta = distances - distances[0]
    weights = np.exp(-delta / max(delta[-1], .04))
    score = weights * residual[selected]
    info = weights * variance[selected]
    numerator = score.sum()
    denominator = 2. + info.sum()
    ordinary = numerator / denominator
    one_deleted = (numerator-score)/(denominator-info)
    by_era_score = np.bincount(eras[selected], weights=score, minlength=4)
    by_era_information = np.bincount(eras[selected], weights=info, minlength=4)
    group_deleted = (numerator-by_era_score)/(denominator-by_era_information)
    placebo = weights @ shuffle[selected] / denominator
    return ordinary, one_deleted.min(), one_deleted.max(), group_deleted.min(), group_deleted.max(), placebo


def compare_fold(views, groups, y, families, train, query, seed):
    assert not np.isin(groups[train], groups[query]).any()
    x = np.column_stack(views)
    base = train_pilot(x,y,groups,train,query)
    p = expit(base[train])
    residual = y[train] - p
    variance = p * (1-p)
    # Preserve the score bin and whether any personal or retail fee was observed.
    rng = np.random.default_rng(seed)
    bins = 8 * families[train] + np.digitize(p, [.1,.2,.35,.5,.65,.8,.9])
    shuffled = residual.copy()
    for level in np.unique(bins):
        rows = np.flatnonzero(bins==level)
        shuffled[rows] = rng.permutation(residual[rows])
    context = np.column_stack([
        ((v-v[train].mean(0))/v[train].std(0).clip(.15)).clip(-5,5)/np.sqrt(v.shape[1])
        for v in views
    ])
    eras = np.searchsorted(np.quantile(np.unique(groups[train]),[.25,.5,.75]),groups[train])
    output = np.empty((len(query), len(SCORES)))
    output[:,0] = base[query]
    for start in range(0,len(query),128):
        subset = query[start:start+128]
        distance = cdist(context[subset],context[train],'sqeuclidean')
        distance += (families[subset,None]!=families[train])*.75
        for i,d in enumerate(distance):
            output[start+i,1:] = witness_delta(d,groups[train],eras,residual,variance,shuffled)
    return output


def run():
    ids,y,parent,known,later,same,quiet,_ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    groups = frame.PassengerId.str[:4].astype(int).to_numpy()
    bills = frame[FEES].gt(0).to_numpy()
    retail = bills[:,[1,2]].any(1)
    personal = bills[:,[0,3,4]].any(1)
    families = 2*personal + retail
    views = matrices(frame)
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as archive:
        np.testing.assert_array_equal(ids,archive['ids'])
        margin = archive['conf']
    assert np.all(margin>=0)
    learnable = known & ~np.isin(groups[:n],np.unique(groups[:n][later]))
    wrong = y != parent[:n]
    sign = np.where(parent,-1,1)
    def stats(rule):
        scopes = dict(all=known,common=known&same[:n],persistent=known&quiet[:n],
                    zero_receipt=known&(families[:n]==0),mixed=known&(families[:n]==3),late=known&later)
        return {name:count(rule[:n],mask,wrong) for name,mask in scopes.items()} | {'test':int(rule[n:].sum())}
    OUT.mkdir(exist_ok=True)
    part = {}
    policies = []
    for tag in TAGS:
        fold = (groups*4//(groups.max()+1) if tag=='contiguous' else allocation(groups,tag,4))
        scores = np.full((len(ids),len(SCORES)),np.nan)
        for k in range(4):
            t = np.flatnonzero(learnable&(fold[:n]!=k))
            q = np.flatnonzero(fold==k)
            scores[q] = compare_fold(views,groups,y,families,t,q,34187+k)
        assert np.isfinite(scores).all()
        pilot,pooled,one_low,one_high,era_low,era_high,shuffle = scores.T
        anchor_opposes = pilot*sign>0
        naive = pooled*sign>margin
        one = np.where(sign>0,one_low,-one_high)>margin
        era = np.where(sign>0,era_low,-era_high)>margin
        random = shuffle*sign>margin
        rules = dict(pooled=naive, independent_bookings=naive&one, independent_eras=naive&one&era,
                     corroborated=naive&one&era&anchor_opposes&~random,
                     genuinely_new=naive&one&era&~anchor_opposes&~random, shuffled=random)
        policies.append(rules)
        part[tag] = dict(actions={name:stats(v) for name,v in rules.items()},
            standalone_pilot=int(np.sum(known&((pilot[:n]>=0)==y))),
            standalone_pooled=int(np.sum(known&((pilot[:n]+pooled[:n]>=0)==y))))
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,scores=scores,**rules)
    repeated = {name:np.stack([p[name] for p in policies]).sum(0)>=2 for name in policies[0]}
    part['repeated'] = {name:stats(v) for name,v in repeated.items()}
    np.savez_compressed(OUT/'actions.npz',ids=ids,y=y,parent=parent,**repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611,models=SCORES,results=part,method=
        'Select similarity witnesses without looking at either their outcomes or the query label. '
        'Only the nearest member of each of 32 different training bookings can contribute a residual. '
        'Each residual uses a model that omitted its own booking. Confirm the proposed correction after '
        'dropping any one witness and separately any one chronological quartile of training bookings. '
        'Use as the control a permutation within the same receipt category and baseline-score bin. '
        'Fit only on earlier bookings and exclude whole query orders. Apply the archived confidence '
        'as a fixed log-odds threshold for overturning the current scored decision.'),
        indent=2)+'\n')
    print(part['repeated'])


if __name__=='__main__':
    with threadpool_limits(1):
        run()
