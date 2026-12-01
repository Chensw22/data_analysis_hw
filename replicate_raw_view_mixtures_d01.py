"""Validate the fixed context-dependent mixture from fresh raw bookings with two tree learners."""
import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,FEES,count
from blind_neural_kernel_benchmark_d01 import allocation
from five_scored_releases_d01 import load
from learn_when_to_ignore_manifest_fields_d01 import OUT as FIRST, MASKS, mixture
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices

OUT=ART/'dec01_replicate_raw_view_mixtures'
REPORT=ROOT/'reports/nov23_matched_learning_curve/replicate_raw_view_mixtures_d01.json'


def learners(designs,y,train,q,k):
    out=np.empty((2,len(q),len(designs)))
    for j,x in enumerate(designs):
        light=boost().fit(x[train],y[train])
        cat=CatBoostClassifier(iterations=280,depth=6,learning_rate=.065,l2_leaf_reg=5,verbose=False,
                               allow_writing_files=False,thread_count=2,random_seed=713+k).fit(x[train],y[train])
        for m,fit in enumerate((light,cat)):
            out[m,:,j]=fit.predict_proba(x[q])[:,1]
    return out


def main():
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    g=frame.PassengerId.str[:4].to_numpy()
    y=frame.Transported.dropna().to_numpy(bool)
    n=len(y)
    views=matrices(frame)
    xs=[np.column_stack([v for j,v in enumerate(views) if mask&(1<<j)]) for mask in MASKS]
    fees=frame[FEES]
    active=fees.gt(0).to_numpy()
    ctx=np.column_stack((np.ones(len(g)),active[:,[1,2]].any(1),active[:,[0,3,4]].any(1),
          fees.isna().any(axis=1),fees.gt(0).sum(axis=1)/5,frame.CryoSleep.eq(True),frame.CryoSleep.isna(),
          frame.HomePlanet.eq('Earth'),frame.HomePlanet.eq('Mars'),frame.Age.lt(13),frame.Cabin.isna(),
          frame.PassengerId.str[:4].duplicated(keep=False),frame.Age.isna())).astype(float)
    fold=allocation(g,'dec01-independent-62533',3)
    inner=allocation(g,'dec01-independent-inner-41999',3)
    pred=np.full((2,len(g),2),np.nan)
    for k in range(3):
        tr=np.flatnonzero(fold[:n]!=k)
        q=np.flatnonzero(fold==k)
        bank=np.full((2,len(tr),5),np.nan)
        for j in range(3):
            grow=tr[inner[tr]!=j]
            cal=np.flatnonzero(inner[tr]==j)
            assert not np.isin(g[grow],g[q]).any() and not np.isin(g[grow],g[tr[cal]]).any()
            bank[:,cal]=learners(xs,y,grow,tr[cal],3*k+j)
        raw=learners(xs,y,tr,q,k)
        for m in range(2):
            pred[m,q,0]=raw[m,:,0]
            pred[m,q,1]=mixture(bank[m],ctx[tr],y[tr],raw[m],ctx[q])
        print(k,flush=True)
    assert np.isfinite(pred).all()
    ids,truth,b,known,later,five,hard=load()
    np.testing.assert_array_equal(ids,frame.PassengerId)
    np.testing.assert_array_equal(y,truth)
    with np.load(FIRST/'aligned.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        original=(a['base']==b)&((a['p'][:,1]>=.5)!=b)
    fresh=((pred[:,:,0]>=.5)==b)&((pred[:,:,1]>=.5)!=b)
    votes=dict(original=original,new_light=fresh[0],new_cat=fresh[1],new_agree=fresh.all(0),
               original_plus_either=original&fresh.any(0),original_plus_both=original&fresh.all(0),
               majority_three=(original.astype(int)+fresh.sum(0))>=2)
    def measure(v,a):
        m=v&a
        return dict(all=count(m[:n],known,y!=b[:n]),earlier=count(m[:n],known&~later,y!=b[:n]),
                    later=count(m[:n],later,y!=b[:n]),test=int(m[n:].sum()))
    result={k:{r:measure(v,a) for r,a in dict(all=np.ones(len(g),bool),five=five,shared=hard).items()} for k,v in votes.items()}
    native={k:{str(i):np.sum((p[:n][fold[:n]==i]>=.5)==y[fold[:n]==i,None],axis=0).tolist() for i in range(3)}
            for k,p in zip(('LightGBM','CatBoost'),pred)}
    result.update(native_correct_counts=native,method='Entirely fresh disjoint order panels and new inner fit '
          'allocations. Both tree architectures learn the fixed context-based mixture of five raw-data models, '
          'without historical score or incumbent data during training. Compare native benchmark and transfer.')
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,reference=b,pred=pred,original=original,fresh=fresh)
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    print({k:(v['all'],v['shared']) for k,v in result.items() if k in votes},flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
