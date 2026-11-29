"""Repeat the positive-direction receipt adjustment on three newly seeded booking splits."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from coupled_service_champion_n29 import NAME as PARENT, data, source
from integrated_receipt_reference_n29 import context_and_donors, score
from verify_zero_receipt_density_n29 import sha256, validate_submission, write

NAME='proposal_n29_integrated_receipt_direction'
SEEDS=(29621,29871,29449)


def edits(raw,b):
    return ~b & (raw[:,:,0]<=0).all(1) & (raw[:,:,3]>0).all(1)


def replay(packet):
    p=packet['parent']
    return np.where(edits(packet['scores'],p>=.5),1-p,p)


def run():
    frame,y,g,ids,folds,conf,base,masks,_=data()
    n=len(y)
    x,amount,donors=context_and_donors(frame)
    result={}
    def assess(raw,tag):
        b=base[tag][:n]
        change=edits(raw,b)
        row={s:count(change,mask,b!=y) for s,mask in masks[tag].items()}
        row['corrected_accuracy']=float(((change^b)==y)[masks[tag]['all']].mean())
        return row
    with np.load(ART/'nov29_integrated_receipt_reference/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        np.testing.assert_array_equal(z['y'],y)
        for tag in folds:
            result[tag]=assess(z[tag][:n],tag)
        test=z['random'][n:]
        np.testing.assert_array_equal(test,z['ordered'][n:])
    for seed in SEEDS:
        raw=np.zeros((n,2,4))
        for t,hold in GroupKFold(8,shuffle=True,random_state=seed).split(x[:n],groups=g):
            q=hold[~base['random'][hold]]
            assert not np.isin(g[t],g[q]).any()
            raw[q]=score(x,amount,donors,y,t,q)
        result[str(seed)]=assess(raw,'random')
        print(seed,result[str(seed)]['all'],result[str(seed)]['new_orders'],flush=True)
    write(ROOT/'reports/nov23_matched_learning_curve/integrated_receipt_direction_replication.json',result)
    if not all(result[str(s)]['all']['fixed']>result[str(s)]['all']['harmed'] for s in SEEDS):
        return
    p,b,digest=source(PARENT,frame.iloc[n:])
    np.testing.assert_array_equal(b,base['random'][n:])
    packet=dict(parent=p,ids=ids[n:],scores=test)
    dst=ART/NAME
    dst.mkdir(exist_ok=True)
    frozen=dst/'inputs.npz'
    np.savez_compressed(frozen,**packet)
    prediction=replay(packet)
    with np.load(frozen) as stored:
        again=replay(stored)
    np.testing.assert_array_equal(prediction,again)
    flag=edits(test,b)
    np.testing.assert_array_equal(prediction>=.5,flag^b)
    csv=dst/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=prediction>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=prediction,reload_probability=again)).to_csv(dst/'test_probabilities.csv',index=False)
    check=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert not any(json.loads(f.read_text()).get('file_sha256')==check['sha256'] for f in (ROOT/'reports').glob('*/online_attempts/*.json'))
    version=NAME.removeprefix('proposal_')
    for folder in (dst,ROOT/'reports'/NAME):
        write(folder/'manifest.json',dict(**check,version=version,parents={PARENT:digest},training_rows=n,
              model_sha256=sha256(frozen),reload_difference=0,changed=int(flag.sum())))
        write(folder/'selection.json',dict(version=version,local=result,rule='Both intact receipt banks move a direct nontransport call above half; incumbent also calls nontransport.',
              limitation='Direction selected in the first two schemes. The three new schemes repeat the same labeled rows and incumbent replay.'))
    print(check,int(flag.sum()),flush=True)


if __name__=='__main__':
    with threadpool_limits(2):
        run()
