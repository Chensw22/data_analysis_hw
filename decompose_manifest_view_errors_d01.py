"""Attribute prediction errors to complete manifest blocks, with all 16 models trained on unseen-order splits."""
import json
from math import factorial

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,FEES,count
from blind_neural_kernel_benchmark_d01 import allocation
from five_scored_releases_d01 import load
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices

OUT = ART/'dec01_decompose_manifest_view_errors'
REPORT = ROOT/'reports/nov23_matched_learning_curve/decompose_manifest_view_errors_d01.json'
NAMES = ('registration','own_bills','own_cabin','booking_and_companions')


def all_views(views,y,train,query):
    scores = np.empty((len(query),16))
    scores[:,0] = logit((y[train].sum()+1)/(len(train)+2))
    for mask in range(1,16):
        x=np.column_stack([v for j,v in enumerate(views) if mask & (1<<j)])
        clf = boost().fit(x[train],y[train])
        scores[:,mask] = clf.predict(x[query],raw_score=True)
    return scores


def effects(s):
    columns = []
    for j in range(4):
        contribution = np.zeros(len(s))
        for mask in range(16):
            if mask & (1<<j):
                continue
            k=mask.bit_count()
            weight=factorial(k)*factorial(3-k)/factorial(4)
            contribution += weight * (s[:,mask|(1<<j)]-s[:,mask])
        columns.append(contribution)
    result=np.column_stack(columns)
    np.testing.assert_allclose(result.sum(1)+s[:,0],s[:,15],atol=1.e-8)
    return result


def calibrate(s,y):
    x=effects(s)
    def loss(delta):
        logit_score=s[:,15]+x@delta
        return ((np.logaddexp(0,logit_score)-y*logit_score).sum()+8*np.dot(delta,delta),
                x.T@(expit(logit_score)-y)+16*delta)
    fit=minimize(loss,np.zeros(4),method='L-BFGS-B',bounds=[(-1,1)]*4,jac=True)
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def main():
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    ids=f.PassengerId.to_numpy(str)
    y=f.Transported.dropna().to_numpy(bool)
    n=len(y)
    g=f.PassengerId.str[:4].to_numpy()
    folds=allocation(g,'dec01-held-93719',3)
    inner=allocation(g,'dec01-cal-73907',5)
    views=matrices(f)
    s=np.full((len(ids),16),np.nan)
    calibrated=np.full(len(ids),np.nan)
    weights=[]
    for k in range(3):
        tr=np.flatnonzero(folds[:n]!=k)
        q=np.flatnonzero(folds==k)
        learn=tr[inner[tr]!=0]
        cal=tr[inner[tr]==0]
        assert not np.isin(g[tr],g[q]).any() and not np.isin(g[learn],g[cal]).any()
        weight=calibrate(all_views(views,y,learn,cal),y[cal])
        s[q]=all_views(views,y,tr,q)
        calibrated[q]=s[q,15]+effects(s[q])@weight
        weights.append((1+weight).tolist())
        print(k,flush=True)
    assert np.isfinite(s).all() and np.isfinite(calibrated).all()
    ids2,y2,b,known,later,five,hard=load()
    np.testing.assert_array_equal(ids2,ids)
    np.testing.assert_array_equal(y2,y)
    with np.load(ART/'dec01_blind_neural_kernel_benchmark/aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        np.testing.assert_allclose(a['scores'][:,0],s[:,15],atol=1.e-10)
    wr=y!=b[:n]
    charged=f[FEES].gt(0).to_numpy()
    mixed=charged[:,[1,2]].any(1)&charged[:,[0,3,4]].any(1)
    full=s[:,15]>=0
    drops=(s[:,[15^(1<<j) for j in range(4)]]>=0)
    # A rescue from suppressing one block requires the full raw model to agree
    # with the historic parent; no row-specific label is used to form these votes.
    reaches=(full==b)[:,None] & (drops!=b[:,None])
    tasks={name:reaches[:,j] for j,name in enumerate(NAMES)}
    tasks['any_drop']=reaches.any(1)
    tasks['two_drops']=reaches.sum(1)>=2
    tasks['learn_scales']=(full==b)&((calibrated>=0)!=b)
    tasks['learn_and_drop']=tasks['learn_scales'] & tasks['any_drop']
    def stats(v,m):
        flag=v&m
        return dict(all=count(flag[:n],known,wr),later=count(flag[:n],later,wr),test=int(flag[n:].sum()))
    regions=dict(all=np.ones(len(ids),bool),five=five,shared=hard,shared_zero_positive=hard&b&~charged.any(1),
                 shared_mixed_negative=hard&~b&mixed)
    estimates={k:{r:stats(v,m) for r,m in regions.items()} for k,v in tasks.items()}
    true_contrib=effects(s[:n]) * np.where(y,1.,-1.)[:,None]
    reason={}
    for name,zone in regions.items():
        mask=zone[:n]&known&wr
        reason[name]=dict(errors=int(mask.sum()),mean_logodds_for_true_outcome=true_contrib[mask].mean(0).tolist(),
                          most_negative_contribution=np.bincount(np.argmin(true_contrib[mask],axis=1),minlength=4).tolist())
    raw_accuracy={str(k):float(np.mean((s[:n,k]>=0)==y)) for k in range(16)}
    report=dict(order=NAMES,weights=weights,view_subset_accuracy=raw_accuracy,
                recalibrated_accuracy=float(((calibrated[:n]>=0)==y).mean()),strategies=estimates,attribution=reason,
                method='Train all 16 combinations of four input blocks on the same raw, book-disjoint three-fold '
                'partition. Exact Shapley values of log-odds compare refitted models; they describe how the '
                'model uses the blocks and do not establish a cause of transport. Block-weight recalibration '
                'is fitted only on separate inner orders. Historical references used only for post-fit comparison.')
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,scores=s,calibrated=calibrated,reference=b,fold=folds)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(reason['shared'],{k:v['shared']['all'] for k,v in estimates.items()},flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
