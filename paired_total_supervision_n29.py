"""Learn from transport counts of pairs of similar passengers from separate bookings."""
import json
import lightgbm as lgb
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit
from threadpoolctl import threadpool_limits
from age_hazard_evidence_n29 import data,ART,ROOT,count
from paired_view_interactions_n28 import matrices


def partners(x,groups,seed,local):
    rng=np.random.default_rng(seed)
    n=len(groups)
    if local:
        distance=x[:,x.std(0)>.05]
        distance=(distance-distance.mean(0))/distance.std(0).clip(.4)
        ix=cKDTree(distance).query(distance,k=18,workers=1)[1]
    else:ix=rng.integers(0,n,(n,30))
    priority=rng.random(ix.shape);priority[groups[ix]==groups[:,None]]=2.
    ix=np.take_along_axis(ix,np.argsort(priority,axis=1)[:,:3],axis=1)
    assert not (groups[ix]==groups[:,None]).any()
    return ix


def objective(labels,ix):
    row=np.repeat(np.arange(len(labels)),ix.shape[1])
    peer=ix.ravel()
    total=labels[row].astype(int)+labels[peer]
    degree=np.bincount(np.r_[row,peer],minlength=len(labels))
    def grad(raw,dataset):
        p=expit(raw)
        # For exactly one positive, the conditional probability that the first is
        # positive is the logistic of their log-odds difference.
        first=np.where(total==1,expit(raw[row]-raw[peer]),total/2)
        pos=np.bincount(row,weights=first,minlength=len(labels))+np.bincount(peer,weights=total-first,minlength=len(labels))
        # Individual examples and pair endpoints each get a fixed total weight.
        weight=.4+.6*degree/degree.mean()
        gradient=weight*p-.4*labels-.6*pos/degree.mean()
        return gradient,weight*(p*(1-p)).clip(1e-5)
    return grad


def run():
    frame,y,g,ids,folds,conf,base,masks,solo=data();n=len(y)
    x=np.column_stack(matrices(frame));report={};saved={}
    for tag,fold in folds.items():
        raw=np.empty((len(frame),3))
        for k in range(9):
            tr=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(ids))
            if k==8 and tag=='ordered':raw[q]=saved['random'][q];continue
            assert not np.isin(g[tr],frame.PassengerId.iloc[q].str[:4]).any()
            train=lgb.Dataset(x[tr],label=y[tr],free_raw_data=False)
            for j,local in enumerate([None,False,True]):
                if local is None:obj='binary'
                else:obj=objective(y[tr],partners(x[tr],g[tr],29133,local))
                params=dict(objective=obj,num_threads=2,num_leaves=19,min_data_in_leaf=36,verbosity=-1,
                     learning_rate=.045,lambda_l2=4,force_col_wise=True,boost_from_average=False)
                model=lgb.train(params,train,num_boost_round=225)
                raw[q,j]=model.predict(x[q],raw_score=True,num_threads=2)
        direct,sham,near=raw.T
        b=base[tag];margin=np.where(b,1,-1)*conf
        vote=((near>=0)!=b)&((margin+near-direct>=0)!=b)
        sham_vote=((sham>=0)!=b)&((margin+sham-direct>=0)!=b)
        rules=dict(native=(near>=0)!=b,relative=vote,local_effect=vote&((margin+near-sham>=0)!=b),
                   two_pairs=vote&sham_vote)
        r={};report[tag]={'native':((raw[:n]>=0)==y[:,None]).mean(0).tolist(),'rules':r}
        for label,flag in rules.items():
            r[label]={s:count(flag[:n],m,b[:n]!=y) for s,m in masks[tag].items()}
            r[label]['test']=int(flag[n:].sum())
        saved[tag]=raw;print(tag,r['local_effect'],flush=True)
    out=ART/'nov29_paired_total_supervision';out.mkdir(exist_ok=True)
    np.savez_compressed(out/'aligned.npz',ids=ids,y=y,**saved)
    (ROOT/'reports/nov23_matched_learning_curve/paired_total_supervision.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
