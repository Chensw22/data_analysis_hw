"""Repeat the frozen dual-placement correction and serialize its scored-parent delta."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from cabin_basket_dependence_n29 import contexts, policies, predict
from coupled_service_champion_n29 import NAME as PARENT, data, source
from verify_zero_receipt_density_n29 import sha256, validate_submission, write

NAME='proposal_n29_cabin_basket_concordance'
SEEDS=(29247,29923)


def edit(raw,b,conf):
    # This rule makes no subgroup restriction on bills, age, or order size.
    sign=np.where(b,-1.,1.)[:,None]
    return ((raw[:,:,0]*sign>0) & (raw[:,:,1]*sign>conf[:,None])).all(1)


def replay(packet):
    p=packet['parent']
    flagged=edit(packet['scores'],p>=.5,packet['confidence'])
    return np.where(flagged,np.where(p==.5,np.nextafter(.5,0),1-p),p)


def run():
    frame,y,g,ids,folds,conf,base,masks,_=data()
    n=len(y)
    sources,bill=contexts(frame)
    with np.load(ART/'nov29_nested_solo_error_pairs/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        core=z['shared_solo']
    def assess(raw,tag):
        b=base[tag][:n]
        act=edit(raw,b,conf[:n])
        np.testing.assert_array_equal(act,policies(raw,b,conf[:n],bill[:n])['both'])
        row={s:count(act,m,b!=y) for s,m in dict(masks[tag],recurring_solo=core).items()}
        row['accuracy']=float(((act^b)==y)[masks[tag]['all']].mean())
        return row
    results={}
    with np.load(ART/'nov29_cabin_basket_dependence/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        np.testing.assert_array_equal(z['y'],y)
        for tag in folds:
            results[tag]=assess(z[tag][:n],tag)
        test=z['random'][n:]
        np.testing.assert_array_equal(test,z['ordered'][n:])
    for seed in SEEDS:
        val=np.empty((n,2,2))
        for t,q in GroupKFold(8,shuffle=True,random_state=seed).split(np.arange(n),groups=g):
            assert not np.isin(g[t],g[q]).any()
            for j,(x,field) in enumerate(sources):
                val[q,j]=predict(x,field,bill,y,t,q)
        results[str(seed)]=assess(val,'random')
        print(seed,results[str(seed)]['all'],results[str(seed)]['new_orders'],flush=True)
    write(ROOT/'reports/nov23_matched_learning_curve/cabin_basket_concordance_replication.json',results)
    if not all(results[str(s)]['all']['fixed']>results[str(s)]['all']['harmed'] for s in SEEDS):
        return
    p,b,digest=source(PARENT,frame.iloc[n:])
    np.testing.assert_array_equal(b,base['random'][n:])
    packet=dict(parent=p,ids=ids[n:],scores=test,confidence=conf[n:])
    dst=ART/NAME
    dst.mkdir(exist_ok=True)
    frozen=dst/'inputs.npz'
    np.savez_compressed(frozen,**packet)
    prediction=replay(packet)
    with np.load(frozen) as stored:
        again=replay(stored)
    np.testing.assert_array_equal(prediction,again)
    change=edit(test,b,conf[n:])
    np.testing.assert_array_equal(prediction>=.5,b^change)
    csv=dst/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=prediction>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=prediction,reload_probability=again)).to_csv(dst/'test_probabilities.csv',index=False)
    check=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert not any(json.loads(f.read_text()).get('file_sha256')==check['sha256'] for f in (ROOT/'reports').glob('*/online_attempts/*.json'))
    version=NAME.removeprefix('proposal_')
    for folder in (dst,ROOT/'reports'/NAME):
        write(folder/'manifest.json',dict(**check,version=version,parents={PARENT:digest},training_rows=n,
              model_sha256=sha256(frozen),reload_difference=0,changed=int(change.sum())))
        write(folder/'selection.json',dict(version=version,local=results,rule='Both deck/basket and side/basket joint odds contradict the incumbent and both exceed matched marginal evidence by the incumbent margin proxy.',
              limitation='Two newly seeded booking fits reuse the labeled passengers and held incumbent decisions.'))
    print(check,int(change.sum()),flush=True)


if __name__=='__main__':
    with threadpool_limits(2):
        run()
