"""Evaluate a six-center query-conditioned in-context training set for Causilo."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'experiments/lightpfn_d02'))
from causilo_manifest_context import features
from scored_causilo_incumbent import load

RELEASE=ROOT/'artifacts/causilo_d02'
sys.path.insert(0,str(RELEASE/'packages'))
from causilo import CausiloClassifier

SEED=441
LIMIT=2048
K=6
FOLDS=(4,0,1,2,3)
BANK=ROOT/'artifacts/dec02_three_action_repair_policy'
OUT=ROOT/'artifacts/causilo_cluster_context_d02'
REPORT=ROOT/'reports/causilo_cluster_context_d02/results.json'
CATEGORICAL=['HomePlanet','Destination','Deck','Side','CryoSleep','VIP']
SPENDING=['RoomService','Spa','VRDeck','FoodCourt','ShoppingMall','TotalPaid']


def distances(x,train,query):
    num=x.drop(columns=CATEGORICAL).copy()
    num[SPENDING]=np.log1p(num[SPENDING])
    impute=SimpleImputer(strategy='median').fit(num.iloc[train])
    num_missing=num.isna().to_numpy(dtype=float)
    filled=impute.transform(num)
    scaler=StandardScaler().fit(filled[train])
    cat=x[CATEGORICAL].astype('string').fillna('?').to_numpy(str)
    enc=OneHotEncoder(sparse_output=False,handle_unknown='ignore').fit(cat[train])
    fields=np.c_[scaler.transform(filled),num_missing,enc.transform(cat)]
    km=KMeans(n_clusters=K,n_init=10,random_state=SEED,algorithm='lloyd').fit(fields[train])
    return km.transform(fields[train]),km.predict(fields[query])


def metrics(y,base,updated,mask):
    previous=(base>=.5)==y
    current=(updated>=.5)==y
    repair=int(np.sum(mask&current&~previous))
    harm=int(np.sum(mask&~current&previous))
    return dict(rows=int(mask.sum()),fixed=repair,damaged=harm,net=repair-harm,correct_before=int((mask&previous).sum()),
                correct_after=int((mask&current).sum()))


def run():
    torch.set_num_threads(3)
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    ids,y,leader,known,later=load()
    frame=pd.concat([pd.read_csv(ROOT/'data/official'/f'{part}.csv',usecols=lambda key:key not in ('Name','Transported'))
                     for part in ('train','test')],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    x,original,groups=features(frame);x=x[original]
    assert len(original)==15
    with np.load(BANK/'design.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        np.testing.assert_array_equal(y,a['y'])
        folds=a['folds'][0];reserved=a['reserved']
    n=len(y)
    with np.load(RELEASE/'aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        light=a['causilo'][:n]
    known_ids=np.flatnonzero(known)
    hard_queries=np.zeros(n,bool)
    score=np.full(n,np.nan)
    b_leader=leader[:n]
    method=dict(k=K,max_context=LIMIT,seed=SEED,features=original,device=device,kv_cache=True,
                retrieval='Median, variance, categorical vocabulary and six k-means centers fitted only on the outer training fold. Distances combine one-hot categorical fields, log1p spending, standardized numeric fields and numeric missing indicators. Select the nearest 2048 training passengers to the query center. All query bookings absent from training.',
                stages='Start with reserved later fold 4 and early fold 0. Stop there if both known sets decrease vs light, the total direct decrease is at least 0.75 percentage points, and both half-delta overlays are nonpositive. Otherwise evaluate all five folds.')
    fingerprint=hashlib.sha256((json.dumps(method,sort_keys=True)+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()).encode()).hexdigest()
    result=dict(reference='59254610',method=method,folds={},status='running')
    REPORT.parent.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
    model=CausiloClassifier(checkpoint_path=RELEASE/'model.safetensors',device=device,random_state=SEED,mode='light',
                            max_context=LIMIT,use_kv_cache=True)
    for k in FOLDS:
        with np.load(BANK/f'reserved-raw-80971_{k}_references.npz') as a:
            np.testing.assert_array_equal(a['ids'],ids)
            train=a['train'];query=np.intersect1d(a['query'],known_ids)
            np.testing.assert_array_equal(query,np.flatnonzero((folds[:n]==k)&known))
            assert not reserved[train].any() and not np.isin(groups[train],groups[query]).any()
        with np.load(RELEASE/f'fold{k}.npz') as a:
            np.testing.assert_array_equal(a['train'],train)
        d,assignment=distances(x,train,query)
        result['folds'][str(k)]=entry=dict(clusters=[])
        for c in range(K):
            selected=train[np.argsort(d[:,c],kind='stable')[:LIMIT]]
            selected=np.sort(selected)  # original row ordering; no positional ordering by proximity in context
            ask=query[assignment==c]
            assert len(selected)==LIMIT and not np.isin(groups[selected],groups[ask]).any()
            path=OUT/f'fold{k}_cluster{c}.npz'
            if path.exists():
                with np.load(path) as a:
                    assert a['fingerprint'].item()==fingerprint
                    np.testing.assert_array_equal(a['ask'],ask)
                    np.testing.assert_array_equal(a['selected'],selected)
                    p=a['p']
            else:
                start=time.monotonic()
                if len(ask):
                    model.fit(x.iloc[selected],y[selected].astype(int))
                    p=np.concatenate([model.predict_proba(x.iloc[rows])[:,1] for rows in np.array_split(ask,(len(ask)+95)//96)])
                else:
                    p=np.empty(0)
                assert np.isfinite(p).all()
                np.savez_compressed(path,selected=selected,ask=ask,p=p,fingerprint=fingerprint)
                print(f'fold {k} center {c}: {len(ask)} rows in {time.monotonic()-start:.1f}s',flush=True)
            score[ask]=p
            entry['clusters'].append(dict(center=c,rows=len(ask),context=len(selected),context_orders=len(np.unique(groups[selected]))))
        assert np.isfinite(score[query]).all()
        hard_queries[query]=True
        upgraded=expit(logit(b_leader.clip(1e-7,1.-1e-7))+.5*(logit(score.clip(1e-7,1.-1e-7))-logit(light.clip(1e-7,1.-1e-7))))
        mask=np.zeros(n,bool);mask[query]=True
        entry['vs_original']=metrics(y,light,score,mask)
        entry['half_delta_vs_59254610']=metrics(y,b_leader,upgraded,mask)
        result['evaluated']={name:{'vs_original':metrics(y,light,score,scope),'half_delta_vs_59254610':metrics(y,b_leader,upgraded,scope)}
                             for name,scope in [('known',hard_queries),('later',hard_queries&later),('early',hard_queries&~later)]}
        print(k,entry['vs_original'],entry['half_delta_vs_59254610'],flush=True)
        REPORT.write_text(json.dumps(result,indent=2)+'\n')
        if k==0:
            both=result['folds'].values()
            obs=result['evaluated']['known']['vs_original']
            if (all(d['vs_original']['net']<0 and d['half_delta_vs_59254610']['net']<=0 for d in both)
                    and obs['net'] / obs['rows'] <= -.0075):
                result['status']='stopped_after_pilot'
                break
    else:
        result['status']='complete'
    np.savez_compressed(OUT/'aligned.npz',ids=ids[:n],y=y,known=known,evaluated=hard_queries,
                        conditioned=score,original=light,leader=b_leader,half_delta=upgraded)
    REPORT.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    with threadpool_limits(3):
        run()
