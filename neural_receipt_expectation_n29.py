"""Condition a pretrained table model on whether a receipt is unusual for its passenger profile."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import logit

from conditional_spending_tabicl_n28 import FEES, raw13
from full_roster_booking_validation_n23 import ROOT, SEED, data as raw_data

OUT=ROOT/'artifacts/nov29_neural_receipt_expectation'


def status(frame, ids, y):
    with np.load(ROOT/'artifacts/nov29_honest_manifest_spend_percentiles/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        np.testing.assert_array_equal(z['y'],y)
        rank=z['rank'][:,:,:,:5]
    observed=frame[FEES].notna().to_numpy()[:,None,None,:]
    # Percentiles use the middle of each point mass, including the mass at zero.
    tail=(abs(rank-.5)*observed).sum(3)/observed.sum(3).clip(1)
    excess=tail[:,:,0]-tail[:,:,1]
    return excess.mean(1)>0, ((excess>0).all(1)|(excess<=0).all(1))


def generate():
    import torch
    from tabicl_routed_context_n23 import TabICLClassifier,DIGEST,WEIGHT
    assert hashlib.sha256(WEIGHT.read_bytes()).hexdigest()==DIGEST
    torch.set_num_threads(2)
    raw,y,g,random=raw_data()
    test=pd.read_csv(ROOT/'data/raw/test.csv',usecols=raw.columns.tolist())
    frame=pd.concat([raw,test],ignore_index=True)
    groups=frame.PassengerId.str[:4].to_numpy()
    ids=frame.PassengerId.to_numpy(str)
    uncommon,_=status(frame,ids,y)
    x=raw13(frame)
    labels=2*y.astype(int)+uncommon[:len(y)]
    ordered=np.empty(len(y),int)
    for k,part in enumerate(np.array_split(np.unique(g),8)):
        ordered[np.isin(g,part)]=k
    OUT.mkdir(exist_ok=True)
    for tag,fold in [('random',random),('ordered',ordered)]:
        for k in range(9):
            if k==8 and tag=='ordered':
                continue
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(len(y),len(frame))
            assert not np.isin(groups[t],groups[q]).any()
            bucket=OUT/f'{tag}_{k}.npz'
            if bucket.exists():
                with np.load(bucket) as z:
                    for key,value in [('t',t),('q',q),('labels',labels[t]),('ids',ids[q]),('uncommon',uncommon[q]),('digest',DIGEST)]:
                        np.testing.assert_array_equal(z[key],value)
                continue
            model=TabICLClassifier(n_estimators=2,model_path=WEIGHT,allow_auto_download=False,device='cpu',
                                   batch_size=1,n_jobs=2,random_state=SEED+k,kv_cache=False,use_amp=False,use_fa3=False)
            model.fit(x.iloc[t],labels[t])
            np.testing.assert_array_equal(model.classes_,np.arange(4))
            mass=model.predict_proba(x.iloc[q]).reshape(len(q),2,2)
            np.testing.assert_allclose(mass.sum((1,2)),1.,atol=1.e-5)
            np.savez_compressed(bucket,t=t,q=q,ids=ids[q],labels=labels[t],uncommon=uncommon[q],mass=mass,digest=DIGEST)
            print(tag,k,flush=True)


def opinions(tag,fold,ids,labels,y):
    n=len(y)
    out=np.empty((len(ids),2))
    for k in range(9):
        t=np.flatnonzero(fold!=k)
        q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(ids))
        source=tag if k<8 else 'random'
        with np.load(OUT/f'{source}_{k}.npz') as z:
            for field,expected in [('t',t),('q',q),('ids',ids[q]),('labels',2*y[t].astype(int)+labels[t]),('uncommon',labels[q])]:
                np.testing.assert_array_equal(z[field],expected)
            p=z['mass']
        joint=p[np.arange(len(q)),:,labels[q].astype(int)]
        out[q]=logit(np.c_[p[:,1].sum(1),joint[:,1]/joint.sum(1)].clip(.001,.999))
    return out


def assess():
    from age_hazard_evidence_n29 import count
    from coupled_service_champion_n29 import data
    from complementary_error_coverage_n29 import votes
    f,y,g,ids,folds,conf,base,masks,_=data()
    label,reliable=status(f,ids,y)
    n=len(y)
    report={}
    for tag,fold in folds.items():
        scores=opinions(tag,fold,ids,label,y)
        b=base[tag]
        plain,joint=(scores*np.where(b,-1,1)[:,None]).T
        gain=(joint>0)&(joint-plain>conf)
        rules=dict(marginal=plain>0,conditional=joint>0,new=(joint>0)&(plain<=0),increment=gain,
                   replicated=gain & reliable,unexpected=gain & reliable & label,typical=gain & reliable & ~label)
        pop=dict(masks[tag],previously_unreached=masks[tag]['hard'] & ~votes(tag,ids,y,b)[:n].any(1))
        rows={}
        for name,flag in rules.items():
            row={s:count(flag[:n],m,b[:n]!=y) for s,m in pop.items()}
            row['test']=int(flag[n:].sum())
            rows[name]=row
        report[tag]=rows
        print(tag,[(k,v['all'],v['previously_unreached'],v['test']) for k,v in rows.items()],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/neural_receipt_expectation.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['generate','assess'])
    if parser.parse_args().stage=='generate':
        generate()
    else:
        assess()
