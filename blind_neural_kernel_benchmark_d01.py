"""Benchmark a fixed neural kernel against boosting in disjoint orders with nested model selection."""
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from five_scored_releases_d01 import load
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices

OUT = ART/'dec01_blind_neural_kernel_benchmark'
REPORT = ROOT/'reports/nov23_matched_learning_curve/blind_neural_kernel_benchmark_d01.json'


def allocation(group,seed,k):
    orders,inv = np.unique(group,return_inverse=True)
    values = [int.from_bytes(hashlib.blake2b(f'{seed}/{s}'.encode(),digest_size=8).digest(),'big')%k for s in orders]
    return np.asarray(values)[inv]


def neural_kernel(x,z):
    # Include an explicit bias dimension, then apply two normalized ReLU layers.
    dot = np.clip(x @ z.T,-1,1)
    tangent = dot.copy()
    for _ in range(2):
        angle = np.arccos(dot)
        derivative = 1-angle/np.pi
        dot = np.clip(dot*derivative+np.sin(angle)/np.pi,-1,1)
        tangent = dot + tangent*derivative
    return tangent/3


def normalized(x):
    v=np.column_stack((np.ones(len(x)),x))
    return v/np.linalg.norm(v,axis=1,keepdims=True)


def learners(views,y,group,train,query,seed):
    assert not np.isin(group[train],group[query]).any()
    raw = np.column_stack(views)
    teacher = boost().fit(raw[train],y[train]).predict(raw[query],raw_score=True)
    rows = np.r_[train,query]
    rng = np.random.default_rng(seed)
    landmarks = np.sort(rng.choice(len(train),min(384,len(train)),replace=False))
    parts = []
    for x in views:
        xx = ((x[rows]-x[train].mean(0))/np.maximum(x[train].std(0),.15)).clip(-4,4)
        parts.append(xx/np.sqrt(xx.shape[1]))
    joint = normalized(np.column_stack(parts))
    combined = neural_kernel(joint,joint[landmarks])
    separate = np.zeros_like(combined)
    for p in parts:
        cosine = normalized(p)
        separate += neural_kernel(cosine,cosine[landmarks])/len(parts)
    logits = []
    for kernel in (separate,combined):
        gram = kernel[landmarks]
        eig,vec = eigh((gram+gram.T)/2)
        good = eig>1.e-7
        features = (kernel @ vec[:,good])/np.sqrt(eig[good])
        learner = LogisticRegression(C=12,max_iter=500).fit(features[:len(train)],y[train])
        logits.append(learner.decision_function(features[len(train):]))
    return np.column_stack((teacher,*logits))


def blend_weights(s,y):
    # Fit one blending coefficient per kernel only on the inner calibration orders.
    weights = np.linspace(0,1,21)
    chosen = []
    for col in (1,2):
        v = s[:,0,None] + weights*(s[:,col,None]-s[:,0,None])
        loss = (np.logaddexp(0,v) - y[:,None]*v).sum(0) + 2*weights**2
        chosen.append(float(weights[np.argmin(loss)]))
    return chosen


def main():
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    y = frame.Transported.dropna().to_numpy(bool)
    ids = frame.PassengerId.to_numpy(str)
    n = len(y)
    np.testing.assert_array_equal(frame.iloc[:n].Transported.to_numpy(bool),y)
    group = frame.PassengerId.str[:4].to_numpy()
    fold = allocation(group,'dec01-held-93719',3)
    inner = allocation(group,'dec01-cal-73907',5)
    views = matrices(frame)
    scores = np.full((len(ids),5),np.nan)
    weights = {}
    for k in range(3):
        tr = np.flatnonzero(fold[:n]!=k)
        q = np.flatnonzero(fold==k)
        learn = tr[inner[tr]!=0]
        cal = tr[inner[tr]==0]
        pilot = learners(views,y,group,learn,cal,15461+k)
        coef = blend_weights(pilot,y[cal])
        raw = learners(views,y,group,tr,q,24859+k)
        blended = raw[:,0,None] + (raw[:,1:]-raw[:,0,None])*coef
        scores[q] = np.column_stack((raw,blended))
        weights[str(k)] = dict(coefficients=coef,training=int(len(tr)),inner_calibration=int(len(cal)),
                               heldout=int((fold[:n]==k).sum()))
    assert np.isfinite(scores).all()
    # Historical labels, incumbent outputs, hard-error sets and previous model
    # scores enter only after every new training, selection and prediction is over.
    release_ids,truth,b,known,later,same,hard = load()
    np.testing.assert_array_equal(release_ids,ids)
    np.testing.assert_array_equal(truth,y)
    predictions = scores>=0
    pilot,additive,joint,blend_add,blend_joint = predictions.T
    raw_performance = {}
    for k,m in [('all',np.ones(n,bool)),*[(str(i),fold[:n]==i) for i in range(3)]]:
        raw_performance[k] = dict(rows=int(m.sum()),correct=np.sum(predictions[:n][m]==y[m,None],axis=0).tolist(),
              accuracy=np.mean(predictions[:n][m]==y[m,None],axis=0).tolist(),
              brier=np.mean((expit(scores[:n][m])-y[m,None])**2,axis=0).tolist())
    # Transfer a correction only if the raw teacher agrees with the scored parent.
    proposals = dict(blend= (pilot==b)&(blend_joint!=b),additive=(pilot==b)&(blend_add!=b),
               joint_specific=(pilot==b)&(blend_joint!=b)&(blend_add==b),
               both=(pilot==b)&(blend_joint!=b)&(blend_add!=b))
    def measure(v,m):
        flag=v&m
        return dict(all=count(flag[:n],known,y!=b[:n]),later=count(flag[:n],later,y!=b[:n]),test=int(flag[n:].sum()))
    areas = dict(all=np.ones(len(ids),bool),five=same,shared=hard)
    transferred = {k:{z:measure(v,m) for z,m in areas.items()} for k,v in proposals.items()}
    result = dict(raw=raw_performance,transfer=transferred,weights=weights,
              columns=['boost','additive_kernel','joint_kernel','additive_blend','joint_blend'],
              method='One fixed three-way booking partition, one prediction per passenger. Every supervised '
              'stage including the inner blend choice excludes the held-out booking fold. Compare two-layer '
              'ReLU neural tangent kernels over four feature views, trained using a Nystrom approximation with '
              '384 label-blind anchors. Unlabelled booking aggregates use the full manifest. The methods and '
              'splits were frozen before running. This tests current algorithm generalization, not the history '
              'of previous study design, which reused these labels.')
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,scores=scores,fold=fold)
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    print(raw_performance,transferred,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
