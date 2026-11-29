"""Estimate the predictive interaction of solo booking status after residualizing two nuisance models."""
import json
import lightgbm as lgb
import numpy as np
from scipy.special import expit,logit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count,data,design,tree


def fit(x,y,s,g,t,q):
    nuisance=np.empty((len(t),2))
    for train,held in GroupKFold(3,shuffle=True,random_state=2917).split(t,groups=g[t]):
        for j,target in enumerate([y,s]):
            nuisance[held,j]=tree().fit(x[t[train]],target[t[train]]).predict_proba(x[t[held]])[:,1]
    full=[tree().fit(x[t],v[t]).predict_proba(x[q])[:,1] for v in [y,s]]
    direct=tree().fit(np.c_[x[t],s[t]],y[t]).predict(np.c_[x[q],s[q]],raw_score=True)
    ordinary=tree().fit(x[t[s[t]]],y[t[s[t]]]).predict(x[q],raw_score=True)
    mu,prop=nuisance.T
    # In the overlap region, fit the local solo/non-solo difference to out-of-fold residuals.
    exposure=s[t]-prop.clip(.025,.975)
    def readout(d):
        weight=d*d
        learner=lgb.LGBMRegressor(n_estimators=120,num_leaves=9,min_child_samples=48,learning_rate=.035,
                                  reg_lambda=7,n_jobs=2,verbosity=-1)
        effect=learner.fit(x[t],(y[t]-mu)/d,sample_weight=weight/weight.mean()).predict(x[q])
        return logit(np.clip(full[0]+(s[q]-full[1])*effect,.005,.995))
    shuffled=exposure.copy();rng=np.random.default_rng(2918)
    bins=np.digitize(prop,np.quantile(prop,np.arange(1,10)/10))
    for k in np.unique(bins):
        ix=np.flatnonzero(bins==k);shuffled[ix]=rng.permutation(exposure[ix])
    return np.column_stack([logit(full[0]),direct,ordinary,readout(exposure),readout(shuffled)])


def run():
    frame,y,g,ids,folds,conf,base,masks,s=data();n=len(y)
    # Exclude booking size and any companion-derived quantities from all nuisance covariates.
    x=np.c_[design(frame)[:,:-1],frame.Age.fillna(-1)]
    saved,report={},{}
    for tag,fold in folds.items():
        scores=np.empty((len(frame),5))
        for k in range(9):
            tr=np.flatnonzero(fold!=k);q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(frame))
            if k==8 and tag=='ordered':scores[q]=saved['random'][q];continue
            assert not np.isin(g[tr],frame.PassengerId.iloc[q].str[:4]).any()
            scores[q]=fit(x,y,s,g,tr,q)
        blind,direct,only,real,sham=scores.T
        b=base[tag];margin=np.where(b,1.,-1.)*conf
        opp=(real>=0)!=b
        movement=((margin+real-direct>=0)!=b)&opp
        corr=movement&((margin+real-sham>=0)!=b)
        rules={'native':opp,'increment':movement,'solo_vs_sham':corr&s,'solo_both':corr&s&((only>=0)!=b),
               'status_increment':s&opp&((margin+real-blind>=0)!=b)}
        row={}
        for label,flag in rules.items():
            row[label]={scope:count(flag[:n],m,b[:n]!=y) for scope,m in masks[tag].items()}
            row[label]['test']=int(flag[n:].sum())
        saved[tag]=scores;report[tag]=row;print(tag,row['solo_vs_sham'],flush=True)
    out=ART/'nov29_residual_solo_status';out.mkdir(exist_ok=True)
    np.savez_compressed(out/'aligned.npz',ids=ids,y=y,**saved)
    (ROOT/'reports/nov23_matched_learning_curve/residual_solo_status.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
