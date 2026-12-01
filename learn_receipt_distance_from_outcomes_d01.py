"""Learn a distance between manifests from the sensitivity of a kernel outcome predictor."""
import json

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from inventory_support_model_disagreements_d01 import OUT as PREVIOUS
from paired_view_interactions_n28 import matrices
from six_scored_releases_d01 import load

OUT = ART/'dec01_learn_receipt_distance_from_outcomes'
REPORT = ROOT/'reports/nov23_matched_learning_curve/learn_receipt_distance_from_outcomes_d01.json'
TAGS = ('metric-84179', 'metric-73127', 'contiguous')
NAMES = ('fixed', 'learn_receipts', 'learn_all', 'rotated_control')


def geometry(matrix):
    value, vec = np.linalg.eigh(matrix)
    return vec * np.sqrt(np.maximum(value, 0))


def kernel_solution(x,y,learn,centers,metric):
    coords = x @ geometry(metric)
    distances = cdist(coords[centers],coords[centers],'sqeuclidean')
    bandwidth = np.median(distances[distances>0])
    def kernel(rows):
        return np.exp(-cdist(coords[rows],coords[centers],'sqeuclidean')/(2*bandwidth))
    features = kernel(learn)
    target = y[learn].astype(float)*2-1
    intercept = target.mean()
    # Penalize the norm of the function in the landmark kernel as well as a small
    # numerical stabilization for identical or nearly duplicated passenger profiles.
    normal = features.T@features + .5*kernel(centers) + .001*np.eye(len(centers))
    coef = solve(normal,features.T@(target-intercept),assume_a='pos')
    return kernel,coef,intercept,bandwidth


def aspect(g):
    covariance = g.T@g
    return covariance * (len(covariance)/max(np.trace(covariance),1.e-12))


def train(views,y,groups,t,q,inner,seed):
    assert not np.isin(groups[t],groups[q]).any()
    x=np.column_stack([((v-v[t].mean(0))/np.maximum(v[t].std(0),.15)).clip(-5,5)/np.sqrt(v.shape[1])
                       for v in views])
    eye=np.eye(x.shape[1])
    learn=t[inner[t]!=0]
    probe=t[inner[t]==0]
    rng=np.random.default_rng(seed)
    pilot=rng.choice(learn,min(len(learn),384),replace=False)
    kernel,coef,_,bw=kernel_solution(x,y,learn,pilot,eye)
    weights=kernel(probe)*coef
    grad=(weights@x[pilot]-weights.sum(1)[:,None]*x[probe])/bw
    # Check the analytical derivative on an untouched input coordinate.
    j=int(np.argmax(abs(grad[0])))
    delta=eye[j]*1.e-5
    def pilot_value(point):
        return np.exp(-np.sum((x[pilot]-point)**2,axis=1)/(2*bw))@coef
    numeric=(pilot_value(x[probe[0]]+delta)-pilot_value(x[probe[0]]-delta))/(2.e-5)
    np.testing.assert_allclose(numeric,grad[0,j],atol=1.e-6)
    a=views[0].shape[1]
    b=a+views[1].shape[1]
    bill=eye.copy()
    bill[a:b,a:b]=aspect(grad[:,a:b])
    full=aspect(grad)
    rotation=np.linalg.qr(rng.normal(size=eye.shape))[0]
    control=rotation@full@rotation.T
    centers=rng.choice(t,min(640,len(t)),replace=False)
    scores=[]
    for change in [eye,bill,full,control]:
        kernel,coef,intercept,_=kernel_solution(x,y,t,centers,.35*eye+.65*change)
        scores.append(kernel(q)@coef+intercept)
    return np.column_stack(scores)


def run():
    ids,y,base,known,later,six,_=load()
    n=len(y)
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,f.PassengerId)
    group=f.PassengerId.str[:4].astype(int).to_numpy()
    views=matrices(f)
    with np.load(PREVIOUS/'aligned.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        quiet=six&~a['votes'].any(1)
    wrong=y!=base[:n]
    paid=f[FEES].gt(0).any(axis=1).to_numpy()
    def stats(v):
        areas=dict(all=known,shared=known&six[:n],quiet=known&quiet[:n],paid=known&paid[:n],late=known&later)
        return {key:count(v[:n],m,wrong) for key,m in areas.items()}|{'test':int(v[n:].sum())}
    OUT.mkdir(exist_ok=True)
    masks=[]
    results={}
    for tag in TAGS:
        folds=group*4//(group.max()+1) if tag=='contiguous' else allocation(group,tag,4)
        inner=allocation(group,tag+'pilot',4)
        s=np.empty((len(ids),len(NAMES)))
        for k in range(4):
            t=np.flatnonzero(folds[:n]!=k)
            q=np.flatnonzero(folds==k)
            s[q]=train(views,y,group,t,q,inner,94753+k)
        assert np.isfinite(s).all()
        fixed,bill,full,placebo=(s>=0).T
        rules=dict(receipt_only=paid&(bill!=base)&(fixed==base),full_only=(full!=base)&(fixed==base),
                   joint_change=paid&(full!=base)&(bill!=base)&(fixed==base),
                   beyond_placebo=(full!=base)&(fixed==base)&(placebo==base))
        masks.append(rules)
        results[tag]=dict(native={key:int((known&((s[:n,j]>=0)==y)).sum()) for j,key in enumerate(NAMES)},
                          actions={key:stats(v) for key,v in rules.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=s,fold=folds,**rules)
        print(tag,results[tag]['native'],flush=True)
    results['repeated']={key:stats(np.stack([r[key] for r in masks]).sum(0)>=2) for key in masks[0]}
    REPORT.write_text(json.dumps(dict(reference=59194640,results=results,method=
        'Fit a kernel ridge pilot on separate orders. On unseen probe features compute the gradient outer '
        'product in receipt coordinates or across the entire manifest. Blend this metric with the original '
        'distance and fit identical landmark kernel regressors on the same outer training bookings. Compare '
        'a random orientation of the learned spectrum, with matched landmarks and ridge penalty. No name or '
        'test outcomes are used. Historical incumbent decisions reused local research labels.'
    ),indent=2)+'\n')
    print(results['repeated'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
