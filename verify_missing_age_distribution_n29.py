"""Repeat the age-missing subgroup rule without changing the original handling of other absent fields."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from cabin_basket_champion_n29 import NAME as PARENT, data, source
from marginalize_missing_registration_n29 import FIELDS, fields, fit, policies
from verify_zero_receipt_density_n29 import sha256, validate_submission, write

NAME='proposal_n29_missing_age_distribution'
SEEDS=(29173,29589,29809)


def edit(raw,missing,b):
    idx=FIELDS.index('AgeBand')
    marginal=(raw[:,:,-1]*missing).sum(1)
    return missing[:,idx] & (marginal*np.where(b,-1.,1.)>0)


def replay(packet):
    p=packet['parent']
    flag=edit(packet['scores'],packet['missing'],p>=.5)
    return np.where(flag,np.where(p==.5,np.nextafter(.5,0),1-p),p)


def run():
    f,y,g,ids,folds,conf,base,masks,_=data()
    n=len(y)
    x,codes,blocks=fields(f)
    missing=np.column_stack(codes)<0
    age=missing[:,FIELDS.index('AgeBand')]
    result={}
    def assess(raw,tag):
        b=base[tag][:n]
        flag=edit(raw,missing[:n],b)
        np.testing.assert_array_equal(flag,age[:n] & policies(raw,missing[:n],b,conf[:n])['any_marginal'])
        row={s:count(flag,m,b!=y) for s,m in masks[tag].items()}
        row['accuracy']=float(((b^flag)==y)[masks[tag]['all']].mean())
        return row
    with np.load(ART/'nov29_marginalize_missing_registration/aligned.npz') as z:
        for k,v in [('ids',ids),('y',y),('missing',missing)]:
            np.testing.assert_array_equal(z[k],v)
        for tag in folds:
            result[tag]=assess(z[tag][:n],tag)
        test=z['random'][n:]
        np.testing.assert_array_equal(test,z['ordered'][n:])
    for seed in SEEDS:
        raw=np.zeros((n,len(codes),4))
        for t,h in GroupKFold(8,shuffle=True,random_state=seed).split(np.arange(n),groups=g):
            q=h[age[h]]
            assert not np.isin(g[t],g[q]).any()
            raw[q]=fit(x,codes,blocks,y,t,q)
        result[str(seed)]=assess(raw,'random')
        print(seed,result[str(seed)]['all'],result[str(seed)]['hard'],flush=True)
    write(ROOT/'reports/nov23_matched_learning_curve/missing_age_distribution_replication.json',result)
    if not all(result[str(seed)]['all']['fixed']>result[str(seed)]['all']['harmed'] for seed in SEEDS):
        return
    p,b,digest=source(PARENT,f.iloc[n:])
    np.testing.assert_array_equal(b,base['random'][n:])
    packet=dict(parent=p,scores=test,missing=missing[n:],ids=ids[n:])
    dst=ART/NAME
    dst.mkdir(exist_ok=True)
    frozen=dst/'inputs.npz'
    np.savez_compressed(frozen,**packet)
    pred=replay(packet)
    with np.load(frozen) as z:
        again=replay(z)
    np.testing.assert_array_equal(again,pred)
    flag=edit(test,missing[n:],b)
    np.testing.assert_array_equal(pred>=.5,b^flag)
    csv=dst/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=pred>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=pred,reload_probability=again)).to_csv(dst/'test_probabilities.csv',index=False)
    check=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert not any(json.loads(z.read_text()).get('file_sha256')==check['sha256'] for z in (ROOT/'reports').glob('*/online_attempts/*.json'))
    version=NAME.removeprefix('proposal_')
    for folder in (dst,ROOT/'reports'/NAME):
        write(folder/'manifest.json',dict(**check,version=version,training_rows=n,parents={PARENT:digest},model_sha256=sha256(frozen),
                                          changed=int(flag.sum()),reload_difference=0))
        write(folder/'selection.json',dict(version=version,local=result,
              rule='Age is missing and the average marginal logits across naturally missing fields disagree with the incumbent.',
              limitation='The age subgroup was chosen after inspecting two protocols. The three new fits still reuse the same labeled passengers.'))
    print(check,int(flag.sum()),flush=True)


if __name__=='__main__':
    with threadpool_limits(2):
        run()
