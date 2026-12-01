"""Assess the actual examples shown to TabICL when local and random context predictions disagree."""
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count
from blind_neural_kernel_benchmark_d01 import allocation
from compare_local_manifest_contexts_d01 import OUT as CONTEXT,TAGS
from five_scored_releases_d01 import load
from locate_unresolved_after_pair_training_d01 import OUT as HISTORY
from paired_view_interactions_n28 import matrices
from route_by_observed_berth_support_d01 import eligible

OUT = ART/'dec01_verify_relevance_of_context_bookings'
REPORT = ROOT/'reports/nov23_matched_learning_curve/verify_relevance_of_context_bookings_d01.json'


def support_features(x,g,lane,pos,y,t,q):
    active,pct=eligible(pos,g,lane,t,q)
    dist=cdist(x[q],x[t],'sqeuclidean')
    # Keep one nearest passenger per actual demonstration booking so large parties count once.
    unique,codes=np.unique(g[t],return_inverse=True)
    best=np.full((len(q),len(unique)),np.inf)
    positive=np.zeros_like(best)
    for i,code in enumerate(codes):
        closer=dist[:,i]<best[:,code]
        best[closer,code]=dist[closer,i]
        positive[closer,code]=y[t[i]]
    rows=np.arange(len(q))[:,None]
    nearest=np.argsort(best,axis=1,kind='stable')[:,:32]
    d=best[rows,nearest]
    truth=positive[rows,nearest]
    return np.c_[active,pct,np.log1p(d[:,0]),np.log1p(d[:,7]),np.log1p(d[:,-1]),
                 truth[:,:8].mean(1),truth.mean(1)]


def run():
    ids,y,b,known,later,_,_=load()
    n=len(y)
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,f.PassengerId)
    with np.load(HISTORY/'aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        remaining=a['new']
    with np.load(CONTEXT/'design.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        folds,tiles=a['folds'],a['tiles']
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        margin=a['conf']
    views=matrices(f)
    cabin=f.Cabin.str.split('/',expand=True)
    pos=pd.to_numeric(cabin[1]).to_numpy()
    lane=(cabin[0]+cabin[2]).fillna('?').to_numpy(str)
    g=f.PassengerId.str[:4].to_numpy()
    wrong=y!=b[:n]
    early=np.r_[known&~later,np.zeros(len(ids)-n,bool)]
    def tally(v):
        return dict(all=count(v[:n],known,wrong),later=count(v[:n],later,wrong),
                    remaining=count(v[:n],known&remaining[:n],wrong),test=int(v[n:].sum()),
                    test_remaining=int((remaining[n:]&v[n:]).sum()))
    OUT.mkdir(exist_ok=True)
    plans=[]
    parts={}
    for tag,fold in zip(TAGS,folds,strict=True):
        s=np.full((len(ids),2,7),np.nan)
        with np.load(CONTEXT/f'{tag}.npz') as a:
            np.testing.assert_array_equal(ids,a['ids'])
            p=a['p']
        for k in range(4):
            train=np.flatnonzero(fold[:n]!=k)
            x=np.column_stack([((v-v[train].mean(0))/np.maximum(v[train].std(0),.15)).clip(-4,4)
                               /np.sqrt(v.shape[1]) for v in views])
            for tile in range(4):
                q=np.flatnonzero((fold==k)&(tiles==tile))
                if not len(q):
                    continue
                with np.load(CONTEXT/f'{tag}_{k}_{tile}.npz') as a:
                    np.testing.assert_array_equal(q,a['q'])
                    for i in range(2):
                        t=a[f'train{i}']
                        assert np.isin(t,train).all() and not np.isin(g[t],g[q]).any()
                        s[q,i]=support_features(x,g,lane,pos,y,t,q)
        assert np.isfinite(s).all()
        local=p[:,1]>=.5
        random=p[:,0]>=.5
        diff=random!=local
        propose=diff&(local!=b)
        target=(local[:n]==y)
        direction=np.where(local,1,-1)
        base=np.c_[local,margin.clip(0,7),local!=b,logit(p.clip(.001,.999))*direction[:,None]]
        distance=np.c_[base,s[:,0,:5],s[:,1,:5]-s[:,0,:5]]
        agreement=(2*s[:,:,5:]-1)*direction[:,None,None]
        evidence=np.c_[distance,agreement[:,0],agreement[:,1]-agreement[:,0]]
        inner=allocation(g,tag+'selection',3)
        prob=np.full((len(ids),3),np.nan)
        for k in range(4):
            for j in range(3):
                t=np.flatnonzero(early&diff&(fold==k)&(inner!=j))
                q=np.flatnonzero(diff&(fold==k)&(inner==j))
                assert not np.isin(g[t],g[q]).any()
                for i,design in enumerate((base,distance,evidence)):
                    scaler=StandardScaler().fit(design[t])
                    model=LogisticRegression(C=.12,max_iter=350).fit(scaler.transform(design[t]).clip(-6,6),target[t])
                    prob[q,i]=model.predict_proba(scaler.transform(design[q]).clip(-6,6))[:,1]
        assert np.isfinite(prob[diff]).all()
        plain,physical,full=(prob>.5).T
        rules=dict(local_wins=propose&full,geometry=propose&physical,new_support=propose&full&~plain,
                   independently_supported=propose&full&physical,unique=propose&full&~physical&~plain)
        plans.append(rules)
        held=known&diff[:n]
        parts[tag]=dict(disagreements=int(held.sum()),local_wins=int(target[held].sum()),
             brier=np.square(prob[:n][held]-target[held,None]).mean(0).tolist(),
             support_rates=s[:n,:,0].mean(0).tolist(),actions={k:tally(v) for k,v in rules.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,available=s,scores=prob,**rules)
    repeated={k:tally(np.stack([p[k] for p in plans]).sum(0)>=2) for k in plans[0]}
    REPORT.write_text(json.dumps(dict(partitions=parts,repeated=repeated,method='Within each shared outer '
          'holdout, learn which of two TabICL contexts wins from other previously known bookings where they '
          'disagree. Use the actual demonstration booking IDs and labels in each context. Compare score-only '
          'calibration, observed lane/nearest-booking support, and extra independent-booking label agreement. '
          'Soft scores apply only on disagreements; all other incumbent decisions are retained.'),indent=2)+'\n')
    print(repeated,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
