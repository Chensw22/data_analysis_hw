"""Fit a mistake readout to boosting trajectories under opposite class weights."""
import hashlib
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count,data,tree
from paired_view_interactions_n28 import matrices


def split_test(groups,tag,train_groups,partition):
    if tag=='ordered':
        limits=[max(train_groups[partition==j]) for j in range(7)]
        return np.searchsorted(limits,groups)
    return np.array([int.from_bytes(hashlib.sha256(('path-outer'+g).encode()).digest()[:4],'big')%8 for g in groups])


def path(x,y,t,q):
    scores=[]
    for weight in [1.,.33,3.]:
        model=tree().set_params(n_estimators=260)
        w=np.where(y[t],weight,1.)
        model.fit(x[t],y[t],sample_weight=w/w.mean())
        snapshots=[model.booster_.predict(x[q],num_iteration=i,raw_score=True,num_threads=2)-np.log(weight)
                   for i in [2,8,25,75,150,260]]
        scores.append(np.column_stack(snapshots))
    return np.stack(scores,axis=1)


def fit_readouts(features,tr,query,wrong):
    results=[]
    for x in features:
        scaler=StandardScaler().fit(x[tr]);z=scaler.transform(x[tr])
        model=LogisticRegression(C=.12,solver='newton-cholesky').fit(z,wrong[tr])
        results.append(model.decision_function(scaler.transform(x[query])))
    return np.column_stack(results)


def run():
    frame,y,g,ids,folds,confidence,base,masks,solo=data();n=len(y)
    x=np.column_stack(matrices(frame));groups=frame.PassengerId.str[:4].to_numpy()
    report,saved={},{}
    for tag,fold in folds.items():
        ref=base[tag];wrong=ref[:n]!=y;known=masks[tag]['all']
        test_folds=split_test(groups[n:],tag,g,fold)
        raw=np.full((len(frame),3,6),np.nan)
        for k in range(8):
            t=np.flatnonzero(fold!=k);q=np.r_[np.flatnonzero(fold==k),n+np.flatnonzero(test_folds==k)]
            assert not np.isin(groups[t],groups[q]).any()
            raw[q]=path(x,y,t,q)
        assert np.isfinite(raw).all()
        signed=raw*np.where(ref,-1.,1.)[:,None,None]
        plain=signed[:,0,:]
        meta=np.c_[ref,solo,confidence,plain[:,-1]]
        residual=(signed[:,1:]-plain[:,None,:]).reshape(len(frame),-1)
        augmented=np.c_[meta,plain[:,:-1],residual,plain.max(1)-plain.min(1),np.mean(signed[:,:,-1]>0,axis=1)]
        feature_sets=[meta,np.c_[meta,plain[:,:-1]],augmented]
        readout=np.full((len(frame),3),np.nan)
        for k in range(8):
            hold=np.flatnonzero(fold==k);unique=np.unique(g[hold]);tq=n+np.flatnonzero(test_folds==k)
            if tag=='random':unique=np.random.default_rng(29149+k).permutation(unique)
            small=np.array_split(unique,4)
            if tag=='random':
                assignment=np.array([int.from_bytes(hashlib.sha256(('path-inner'+s).encode()).digest()[:4],'big')%4 for s in groups[tq]])
            else:assignment=np.searchsorted([max(b) for b in small[:-1]],groups[tq])
            for j,excluded in enumerate(small):
                skip=np.isin(g[hold],excluded)
                tr=hold[(~skip)&known[hold]];q=np.r_[hold[skip],tq[assignment==j]]
                assert not np.isin(groups[tr],groups[q]).any()
                readout[q]=fit_readouts(feature_sets,tr,q,wrong)
        assert np.isfinite(readout).all()
        simple,progress,tilted=readout.T
        rules={'final_score':simple>0,'trajectory':progress>0,'full':tilted>0,
               'increment':(tilted>0)&(simple<=0),'agreed_readouts':(tilted>0)&(progress>0)}
        r={}
        for label,flag in rules.items():
            r[label]={s:count(flag[:n],m,wrong) for s,m in masks[tag].items()}
            r[label]['test']=int(flag[n:].sum())
        report[tag]=r;saved[tag]=readout;saved[tag+'_raw']=raw
        print(tag,r['full'],r['increment'],flush=True)
    dest=ART/'nov29_tilted_learning_paths';dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/'aligned.npz',ids=ids,y=y,**saved)
    (ROOT/'reports/nov23_matched_learning_curve/tilted_learning_paths.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
