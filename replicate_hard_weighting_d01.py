"""Replicate the unconditional hard-weighted tree and evaluate transfer to the frozen incumbent."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from five_scored_releases_d01 import load
from locate_unresolved_after_pair_training_d01 import OUT as PREVIOUS
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from weight_reducible_passenger_losses_d01 import OUT as FIRST, TAGS

OUT = ART/'dec01_replicate_hard_weighting'
REPORT = ROOT/'reports/nov23_matched_learning_curve/replicate_hard_weighting_d01.json'
NEW = ('d01-validation-52919','d01-validation-72077','shifted_blocks')


def fit_pair(x,y,g,fold,tag):
    inner = allocation(g,tag+'inner',4)
    scores = np.full((len(g),2),np.nan)
    for k in range(5):
        t = np.flatnonzero(fold[:len(y)]!=k)
        q = np.flatnonzero(fold==k)
        assert not np.isin(g[t],g[q]).any()
        train_prior = np.full(len(t),np.nan)
        for j in range(4):
            use = inner[t]==j
            grow = t[~use]
            train_prior[use] = boost().fit(x[grow],y[grow]).predict_proba(x[t[use]])[:,1]
        p = np.where(y[t],train_prior,1-train_prior).clip(.001,.999)
        weights = 1+3*(1-p)
        for i,w in enumerate((None,weights/weights.mean())):
            scores[q,i] = boost().fit(x[t],y[t],sample_weight=w).predict(x[q],raw_score=True)
    return scores


def run():
    ids,y,parent,known,later,_,_ = load()
    n = len(y)
    f = pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(f.PassengerId,ids)
    with np.load(PREVIOUS/'aligned.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        unseen = a['new']
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        margin = a['conf']
    x = np.column_stack(matrices(f))
    group = f.PassengerId.str[:4].to_numpy()
    early = np.r_[known&~later,np.zeros(len(ids)-n,bool)]
    truth = y!=parent[:n]
    def tally(flag):
        return dict(all=count(flag[:n],known,truth),later=count(flag[:n],later,truth),
                    unresolved=count(flag[:n],known&unseen[:n],truth), test=int(flag[n:].sum()),
                    test_unresolved=int((flag[n:]&unseen[n:]).sum()))
    OUT.mkdir(exist_ok=True)
    policies = []
    report = {}
    for tag in (*TAGS,*NEW):
        if tag in TAGS:
            with np.load(FIRST/f'{tag}.npz') as a:
                np.testing.assert_array_equal(ids,a['ids'])
                scores = a['scores'][:,:2]
                fold = a['fold']
        else:
            orders,rank = np.unique(group,return_inverse=True)
            fold = ((5*rank+len(orders)//2)//len(orders))%5 if tag=='shifted_blocks' else allocation(group,tag,5)
            scores = fit_pair(x,y,group,fold,tag)
        signed = scores*np.where(parent,-1.,1.)[:,None]
        standard,weighted = signed.T
        move = weighted-standard
        inner = allocation(group,tag+'calibration',3)
        control = np.c_[parent,np.log1p(margin),margin.clip(0,7),standard,standard*np.log1p(margin)]
        treatment = np.c_[control,move,move*np.log1p(margin),move*standard]
        risk = np.full((len(ids),2),np.nan)
        for k in range(5):
            for j in range(3):
                t = np.flatnonzero((fold==k)&(inner!=j)&early)
                q = np.flatnonzero((fold==k)&(inner==j))
                assert not np.isin(group[t],group[q]).any()
                for col,features in enumerate((control,treatment)):
                    scale = StandardScaler().fit(features[t])
                    mdl = LogisticRegression(C=.15,max_iter=400).fit(scale.transform(features[t]).clip(-6,6),truth[t])
                    risk[q,col] = mdl.predict_proba(scale.transform(features[q]).clip(-6,6))[:,1]
        assert np.isfinite(scores).all() and np.isfinite(risk).all()
        plain,hard = (scores>=0).T
        oppose = hard!=parent
        crossing = oppose&(plain==parent)
        calibrated = (risk[:,1]>.5) & oppose
        rules = dict(weighted=oppose,cross=crossing,calibrated=calibrated,
                     calibrated_cross=calibrated&crossing, new_calibration=calibrated&(risk[:,0]<=.5))
        policies.append(rules)
        perf = (plain[:n]==y).sum(),(hard[:n]==y).sum()
        report[tag] = dict(correct=[int(v) for v in perf], net=int(perf[1]-perf[0]),actions={k:tally(v) for k,v in rules.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,scores=scores,risk=risk)
        print(tag,report[tag]['net'],flush=True)
    combined = {}
    for name in policies[0]:
        v = np.stack([p[name] for p in policies])
        first = v[:3].sum(0); second = v[3:].sum(0)
        combined[name] = {key:tally(m) for key,m in dict(original=first>=2,new=second>=2,
                         both_majorities=(first>=2)&(second>=2),all_six=v.all(0)).items()}
    REPORT.write_text(json.dumps(dict(partitions=report,replication=combined,method='The three additional outer '
            'partitions and model settings were fixed after the initial hard-weighted tree improved on all three '
            'initial partitions. The six protocols reuse passengers. Calibrate parent error on other early orders '
            'of the same outer holdout, comparing raw scores and parent margin with the additional weighted shift. '
            'All transfers are relative to the fifth scored leader.'),indent=2)+'\n')
    print(combined,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
