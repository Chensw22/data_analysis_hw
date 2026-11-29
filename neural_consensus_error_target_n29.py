"""Compare learning a transport label and learning a proxy consensus error on identical solo bookings."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score

from conditional_spending_tabicl_n28 import raw13
from full_roster_booking_validation_n23 import ROOT, SEED, data as raw_data

OUT=ROOT/'artifacts/nov29_neural_consensus_error_target'


def generate():
    import torch
    from tabicl_routed_context_n23 import DIGEST, WEIGHT, infer
    assert hashlib.sha256(WEIGHT.read_bytes()).hexdigest()==DIGEST
    torch.set_num_threads(2)
    train,y,g,random=raw_data()
    test=pd.read_csv(ROOT/'data/raw/test.csv',usecols=train.columns.tolist())
    frame=pd.concat([train,test],ignore_index=True)
    ids=frame.PassengerId.to_numpy(str)
    groups=frame.PassengerId.str[:4]
    solo=groups.map(groups.value_counts()).eq(1).to_numpy()
    base=raw13(frame)
    n=len(y)
    history=ROOT/'artifacts/nov29_paired_training_perturbations/aligned.npz'
    OUT.mkdir(exist_ok=True)
    with np.load(history) as z:
        for key,value in [('ids',ids),('y',y),('random_fold',random)]:
            np.testing.assert_array_equal(z[key],value)
        for tag,other in [('random','ordered'),('ordered','random')]:
            fold=z[tag+'_fold']
            bank=z[other]
            for k in range(8):
                p=bank[:,k,:]
                b=p.mean(1)>=.5
                same=((p>=.5)==b[:,None]).all(1)&solo
                t=np.flatnonzero((fold!=k)&same[:n])
                h=np.flatnonzero((fold==k)&same[:n])
                q=np.r_[h,n+np.flatnonzero(same[n:])]
                assert not np.isin(g[t],groups.iloc[q]).any()
                target=(y!=b[:n]).astype(int)
                file=OUT/f'{tag}_{k}.npz'
                if file.exists():
                    with np.load(file) as save:
                        for key,value in [('t',t),('q',q),('target',target[t]),('ids',ids[q]),('baseline',b[q]),('digest',DIGEST)]:
                            np.testing.assert_array_equal(save[key],value)
                    continue
                x=base.copy()
                x['ConsensusTransported']=b.astype(float)
                for j in range(3):
                    x[f'ProxyProbability{j}']=p[:,j]
                outcome=infer(x,y,t,q,SEED+k)
                error=infer(x,target,t,q,SEED+k)
                ordinary=np.where(b[q],1-outcome,outcome)
                np.savez_compressed(file,t=t,q=q,target=target[t],ids=ids[q],baseline=b[q],digest=DIGEST,
                                    estimates=np.column_stack([ordinary,error]))
                print(tag,k,len(t),len(q),flush=True)


def assess():
    from age_hazard_evidence_n29 import ART, count
    from coupled_service_champion_n29 import data
    f,y,g,ids,folds,conf,parent,masks,solo=data()
    n=len(y)
    with np.load(ART/'nov29_nested_solo_error_pairs/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        shared=z['shared_solo']
    result={}
    cache={}
    for tag,fold in folds.items():
        b=parent[tag]
        accum=np.zeros((len(ids),2))
        mass=np.zeros(len(ids),int)
        for k in range(8):
            with np.load(OUT/f'{tag}_{k}.npz') as z:
                q,t=z['q'],z['t']
                assert (fold[t]!=k).all() and (fold[q[q<n]]==k).all()
                np.testing.assert_array_equal(z['ids'],ids[q])
                valid=z['baseline']==b[q]
                accum[q[valid]]+=logit(z['estimates'][valid].clip(.001,.999))
                mass[q[valid]]+=1
        score=accum/mass.clip(1)[:,None]
        enabled=mass>=np.where(np.arange(len(ids))<n,1,4)
        raw,err=score.T
        wrong=b[:n]!=y
        scopes=dict(masks[tag],recurring_solo=shared)
        rows={}
        for name,action in dict(direct=raw>0,error_target=err>0,agree=(raw>0)&(err>0),
                                error_only=(raw<=0)&(err>0)).items():
            flag=action&enabled
            row={s:count(flag[:n],m,wrong) for s,m in scopes.items()}
            row['test']=int(flag[n:].sum())
            rows[name]=row
        eligible=shared & enabled[:n]
        rankings={}
        for j,name in enumerate(['direct','error_target']):
            take=[]
            for k in range(8):
                at=np.flatnonzero(eligible&(fold==k))
                take.extend(at[np.argsort(-score[at,j],kind='stable')[:round(.1*len(at))]])
            rankings[name]=dict(eligible=int(eligible.sum()),eligible_errors=int(wrong[eligible].sum()),
                                inspected=len(take),errors=int(wrong[take].sum()),
                                auc=float(roc_auc_score(wrong[eligible],score[:n,j][eligible])))
        result[tag]=dict(corrections=rows,rankings=rankings)
        cache[tag]=score
        print(tag,[(k,v['all'],v['recurring_solo'],v['test']) for k,v in rows.items()],rankings,flush=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/neural_consensus_error_target.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['generate','assess'])
    if parser.parse_args().stage=='generate':
        generate()
    else:
        assess()
