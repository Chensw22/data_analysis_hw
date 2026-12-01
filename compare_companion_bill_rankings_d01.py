"""Test within-booking outcome ranking without replacing the release's booking totals."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT=ART/'dec01_compare_companion_bill_rankings'
REPORT=ROOT/'reports/nov23_matched_learning_curve/compare_companion_bill_rankings_d01.json'
TAGS=('party-rank-49301','party-rank-63229','contiguous')
MODES=('individual','real_pair','matched_stranger')


def pair_features(x,fees,left,right):
    a,b=x[left],x[right]
    charge_a,charge_b=fees[left],fees[right]
    # The interaction terms compare the original item allocation and totals
    # across the two companions, including opposing service families.
    pa,pb=charge_a>0,charge_b>0
    totals=np.log1p(charge_a.sum(1)+charge_b.sum(1))
    relative=np.log1p(charge_a)-np.log1p(charge_b)
    return np.c_[a,b,a-b,totals,relative,pa&pb,pa^pb,
                 np.log1p(charge_a[:,[1,2]].sum(1))-np.log1p(charge_b[:,[0,3,4]].sum(1))]


def replace_companion(x,group,y,t,left,right,seed):
    result=np.empty(len(right),int)
    scale=x[t].std(0).clip(.2)
    metric=(x/scale).clip(-7,7)
    rng=np.random.default_rng(seed)
    for target in (False,True):
        where=np.flatnonzero(y[right]==target)
        source=t[y[t]==target]
        closest=NearestNeighbors(n_neighbors=24,n_jobs=1).fit(metric[source])
        donor=source[closest.kneighbors(metric[right[where]],return_distance=False)]
        for i,choices in zip(where,donor,strict=True):
            alternatives=choices[group[choices]!=group[left[i]]]
            assert len(alternatives)>0
            result[i]=rng.choice(alternatives[:5])
    np.testing.assert_array_equal(y[result],y[right])
    return result


def predictions(x,fees,groups,y,training,query,edges,seed):
    assert not np.isin(groups[training],groups[query]).any()
    fit_edges=edges[np.isin(edges[:,0],training)]
    test_edges=edges[np.isin(edges[:,0],query)]
    assert np.isin(fit_edges,training).all() and np.isin(test_edges,query).all()
    fit_edges=fit_edges[y[fit_edges[:,0]]!=y[fit_edges[:,1]]]
    # Repeated pairs from the same booking share one unit of influence.
    _,ix,num=np.unique(groups[fit_edges[:,0]],return_inverse=True,return_counts=True)
    edges_oriented=np.vstack([fit_edges,fit_edges[:,::-1]])
    left,right=edges_oriented.T
    weights=1./np.tile(num[ix],2)
    synthetic=replace_companion(x,groups,y,training,left,right,seed)
    train_design=[pair_features(x,fees,left,r) for r in (right,synthetic)]
    first,second=test_edges.T
    before,after=pair_features(x,fees,first,second),pair_features(x,fees,second,first)
    position=np.full(len(x),-1,int)
    position[query]=np.arange(len(query))
    logits=boost().fit(x[training],y[training]).predict(x[query],raw_score=True)
    result=[logits]
    for design in train_design:
        model=boost().fit(design,y[left],sample_weight=weights/weights.mean())
        antisymmetric=(model.predict(before,raw_score=True)-model.predict(after,raw_score=True))/2
        assert np.isfinite(antisymmetric).all()
        centered=expit(antisymmetric)-.5
        total=np.bincount(position[first],weights=centered,minlength=len(query))
        total-=np.bincount(position[second],weights=centered,minlength=len(query))
        result.append(total)
    return np.column_stack(result)


def reassign(scores,parent,bookings):
    adjusted=parent.copy()
    for rows in bookings:
        k=int(parent[rows].sum())
        if k==0 or k==len(rows):
            continue
        ranked=np.lexsort((~parent[rows],-scores[rows]))
        adjusted[rows]=False
        adjusted[rows[ranked[:k]]]=True
        assert int(adjusted[rows].sum())==k
    return adjusted


def run():
    ids,y,parent,known,later,common,quiet,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId)
    group=frame.PassengerId.str[:4].astype(int).to_numpy()
    bookings=list(frame.groupby(group).indices.values())
    edges=np.array([p for rows in bookings for p in combinations(rows,2)])
    x=np.column_stack(matrices(frame))
    fees=frame[FEES].fillna(0).to_numpy(float)
    early=~np.isin(group[:n],np.unique(group[:n][later]))
    eligible=np.zeros(len(ids),bool)
    correct_size=np.zeros(len(y),bool)
    local_eligible=0
    # Verify the maximum achievable gain when the release count is fixed.
    ceiling=0
    ceiling_with_partial=0
    for rows in bookings:
        positive=parent[rows].sum()
        if 0<positive<len(rows):
            eligible[rows]=True
            if rows[-1] >= n:
                continue
            observed_rows=rows[known[rows]]
            true_positives=y[observed_rows].sum()
            true_negatives=len(observed_rows)-true_positives
            minimum_errors=max(0,true_positives-positive)+max(0,true_negatives-(len(rows)-positive))
            gain=int((parent[observed_rows]!=y[observed_rows]).sum()-minimum_errors)
            ceiling_with_partial+=gain
            if len(observed_rows)==len(rows):
                local_eligible+=len(rows)
                correct_size[rows]=true_positives==positive
                ceiling+=gain
    wrong=parent[:n]!=y
    scopes=dict(all=known,common=known&common[:n],persistent=known&quiet[:n],late=later,
                fixed_total_correct=known&correct_size)
    def count_rule(mask):
        return {name:count(mask[:n],m,wrong) for name,m in scopes.items()} | {'test':int(mask[n:].sum())}
    OUT.mkdir(exist_ok=True)
    result={}
    strategies=[]
    for tag in TAGS:
        fold=group*4//(group.max()+1) if tag=='contiguous' else allocation(group,tag,4)
        scores=np.full((len(ids),len(MODES)),np.nan)
        for k in range(4):
            t=np.flatnonzero(early&(fold[:n]!=k))
            q=np.flatnonzero(fold==k)
            scores[q]=predictions(x,fees,group,y,t,q,edges,49261+k)
        assert np.isfinite(scores).all()
        actions=np.column_stack([reassign(s,parent,bookings)^parent for s in scores.T])
        regular,pair,sham=actions.T
        groups_paired=np.unique(group[pair&~regular&~sham])
        # Accept only whole booking reallocations when neither comparison
        # produces any change in that booking.
        beyond=pair & np.isin(group,groups_paired) & ~np.isin(group,np.unique(group[regular|sham]))
        plans=dict(reassign=pair,only_pair=beyond,individual=regular,placebo=sham)
        strategies.append(plans)
        result[tag]={name:count_rule(flag) for name,flag in plans.items()}
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,scores=scores,**plans)
    def valid_majority(flags):
        # The majority of balanced assignments can change the aggregate in a
        # booking with 3+ passengers. Reject those bookings intact.
        changes=np.stack(flags).sum(0)>=2
        for rows in bookings:
            if (parent[rows]^changes[rows]).sum()!=parent[rows].sum():
                changes[rows]=False
        return changes
    stable={key:valid_majority([r[key] for r in strategies]) for key in strategies[0]}
    result['repeated']={name:count_rule(flag) for name,flag in stable.items()}
    current_correct=int((known&~wrong).sum())
    recorded=int(known.sum())
    assert ceiling_with_partial>=ceiling
    report=dict(reference=59199611,results=result,population=dict(eligible=count_rule(eligible),
                  full_known_eligible_people=local_eligible,truth_known_max_net_gain_at_frozen_count=ceiling,
                  max_net_gain_including_partial_orders=ceiling_with_partial,
                  max_accuracy_at_frozen_count=(current_correct+ceiling_with_partial)/recorded,
                  needed_net_gain_to_exceed_85_percent=int(np.floor(.85*recorded))+1-current_correct),
                method='Train signed pair comparisons on opposite observed outcomes within a booking. '
                       'Compare ordinary individual prediction and matching a similar stranger with the same '
                       'opposite training label. Make query comparisons symmetric and hold the scored order '
                       'transport count fixed. Learn from other early bookings only. Reject any aggregated '
                       'majority that would change the total. The diagnostic ceiling uses local truth and '
                       'counts the optimistic improvement achievable through this fixed-count action space. '
                       'For partial orders assign arbitrary predictions to unscored members to maximize the '
                       'possible accuracy on the comparable local rows.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(report['population'],result['repeated'])


if __name__=='__main__':
    with threadpool_limits(1):
        run()
