"""Estimate co-occurrence evidence for every bipartition of the five reported services."""
import json
from itertools import combinations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, FEES, count, tree
from coupled_service_champion_n29 import data
from coupled_service_families_n29 import design

BITS=1<<np.arange(5)
PATTERNS=np.arange(32)
PARTS=[sum(1<<j for j in subset) for size in [1,2] for subset in combinations(range(5),size)]


def tables(x,pattern,y,g,t,q):
    density=np.zeros((len(q),2,32))
    for split,(a,b) in enumerate(GroupKFold(2,shuffle=True,random_state=29681).split(t,groups=g[t])):
        routing,estimate=t[a],t[b]
        assert not np.isin(g[routing],g[estimate]).any()
        forest=ExtraTreesClassifier(n_estimators=64,min_samples_leaf=32,max_features=.8,
                                    n_jobs=2,random_state=29683+split).fit(x[routing],pattern[routing])
        labels=y[estimate].astype(int)
        codes=pattern[estimate]
        prior=np.stack([(np.bincount(codes[labels==s],minlength=32)+.25)/(np.sum(labels==s)+8) for s in [0,1]])
        for estimator in forest.estimators_:
            nodes=estimator.tree_.node_count
            loc=estimator.apply(x[estimate])
            freq=np.bincount((loc*2+labels)*32+codes,minlength=nodes*64).reshape(nodes,2,32)
            lr=estimator.apply(x[q])
            density+=(freq[lr]+18*prior)/(freq[lr].sum(2,keepdims=True)+18)
    density/=128
    np.testing.assert_allclose(density.sum(2),1.,atol=1e-10)
    return density


def predict(x,mask,y,g,t,q):
    p=tables(x,mask,y,g,t,q)
    prior=tree().fit(x[t],y[t]).predict(x[q],raw_score=True)
    scores=[]
    for part in PARTS:
        states=2*((PATTERNS & part)>0).astype(int)+((PATTERNS & (31^part))>0)
        cells=np.stack([p[:,:,states==j].sum(2) for j in range(4)],axis=-1).reshape(len(q),2,2,2)
        left,right=np.divmod(states[mask[q]],2)
        rows=np.arange(len(q))
        joint=cells[rows,:,left,right]
        independent=cells.sum(3)[rows,:,left]*cells.sum(2)[rows,:,right]
        full=np.log(joint[:,1]/joint[:,0])
        extra=full-np.log(independent[:,1]/independent[:,0])
        scores.append(np.c_[prior+full,extra])
    return np.stack(scores,axis=1)


def policies(raw,b,confidence):
    sign=np.where(b,-1.,1.)
    direction=sign[:,None]*raw[:,:,0]
    gain=sign[:,None]*raw[:,:,1]
    def proposed(inds):
        return (direction[:,inds].mean(1)>0)&(gain[:,inds].mean(1)>confidence)
    single=proposed(slice(0,5))
    double=proposed(slice(5,15))
    return dict(all_partitions=proposed(slice(None)),both_sizes=single&double,
                both_sizes_and_majority=single&double&((direction>0).sum(1)>=8))


def run():
    frame,y,g,ids,folds,confidence,base,masks,solo=data()
    n=len(y)
    x,cell=design(frame)
    mask=(frame[FEES].to_numpy()>0)@BITS
    report,archive={},{}
    for tag,fold in folds.items():
        raw=np.empty((len(frame),15,2))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(frame))
            assert not np.isin(g[t],frame.PassengerId.iloc[q].str[:4]).any()
            if k==8 and tag=='ordered':
                raw[q]=archive['random'][q]
            else:
                raw[q]=predict(x,mask,y,g,t,q)
        row={}
        for name,action in policies(raw,base[tag],confidence).items():
            stats={s:count(action[:n],pop,base[tag][:n]!=y) for s,pop in masks[tag].items()}
            stats['paying']=count(action[:n]&(cell[:n]!=0),masks[tag]['all'],base[tag][:n]!=y)
            stats['zero']=count(action[:n]&(cell[:n]==0),masks[tag]['all'],base[tag][:n]!=y)
            stats['test']=int(action[n:].sum())
            row[name]=stats
        report[tag]=row
        archive[tag]=raw
        print(tag,[(k,v['all'],v['paying'],v['zero'],v['test']) for k,v in row.items()],flush=True)
    out=ART/'nov29_all_service_partition_dependence'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'aligned.npz',ids=ids,y=y,**archive)
    (ROOT/'reports/nov23_matched_learning_curve/all_service_partition_dependence.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
