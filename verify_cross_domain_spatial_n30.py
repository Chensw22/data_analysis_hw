"""Refit all three spatial residual components before testing a four-person public candidate."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count
from cabin_basket_champion_n29 import NAME as PARENT,source
from matched_receipt_risk_sets_n29 import design
from paired_view_interactions_n28 import matrices
from spatial_correlation_of_matched_misses_n30 import OUT,geometry,scores
from three_tied_releases_n30 import data
from verify_zero_receipt_density_n29 import sha256,validate_submission,write

NAME='proposal_n30_cross_domain_spatial'
SEEDS=(30863,30983)


def edit(raw,b,conf,eligible):
    signed=raw*np.where(b,-1.,1.)[:,None,None]
    plain,_,own,joint=signed.mean(1).T
    return eligible&(signed[:,:,3]>0).all(1)&(joint-own>conf)&(joint-plain>conf)


def replay(packet):
    p=packet['parent']
    flag=edit(packet['scores'],p>=.5,packet['conf'],packet['eligible'])
    return np.where(flag,np.where(p==.5,np.nextafter(.5,0),1-p),p)


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same=data();n=len(y)
    _,_,dom,_,_=design(f)
    lane,pos=geometry(f);groups=f.PassengerId.str[:4].to_numpy()
    reg,fee,berth,party=matrices(f)
    x=np.c_[reg,fee,pd.get_dummies(pd.Series(lane),dtype=float).to_numpy(),party]
    full=np.c_[x,berth]
    with np.load(OUT/'test.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids[n:]);test=z['scores']
    results={}
    for tag,fold in dict(folds,**{str(s):None for s in SEEDS}).items():
        src=tag if tag in folds else 'random'
        if fold is None:
            fold=np.empty(n,int)
            for k,(_,h) in enumerate(GroupKFold(8,shuffle=True,random_state=int(tag)).split(g,groups=g)):fold[h]=k
        raw=np.empty((n,3,4))
        for k in range(8):
            t=np.flatnonzero(fold!=k);q=np.flatnonzero(fold==k)
            cache=OUT/f'{tag}_{k}.npz'
            if not cache.exists():
                np.savez_compressed(cache,t=t,ids=ids[q],labels=y[t],scores=scores(x,full,groups,lane,pos,dom,y,t,q))
            with np.load(cache) as z:
                for key,val in [('t',t),('ids',ids[q]),('labels',y[t])]:np.testing.assert_array_equal(z[key],val)
                raw[q]=z['scores']
        b=base[src][:n]
        flag=edit(raw,b,conf[:n],same[src][:n]&(lane[:n]!='?'))
        row={s:count(flag,m,b!=y) for s,m in masks[src].items()}
        row['accuracy']=float(((b^flag)==y)[masks[src]['all']].mean())
        row['orders']=int(len(np.unique(g[flag&masks[src]['all']])))
        results[tag]=row
        print(tag,row['all'],row['hard'],flush=True)
    report=dict(local=results,rule='Only act where all three scored incumbents agree and each disjoint rotation of the spatial model opposes them. The cross-domain residual map must gain more adverse log odds than the parent confidence over both the nonspatial pilot and same-domain map.',
                limitation='Small numbers; additional splits refit the spatial learner while reusing the labeled people and archived reference decisions.')
    write(ROOT/'reports/nov23_matched_learning_curve/cross_domain_spatial_replication_n30.json',report)
    nets=[results[str(k)]['all']['fixed']-results[str(k)]['all']['harmed'] for k in SEEDS]
    if min(nets)<0 or sum(nets)<=0:return
    p,b,digest=source(PARENT,f.iloc[n:]);np.testing.assert_array_equal(b,base['random'][n:])
    packet=dict(parent=p,ids=ids[n:],scores=test,conf=conf[n:],eligible=same['random'][n:]&(lane[n:]!='?'))
    dst=ART/NAME;dst.mkdir(exist_ok=True)
    model=dst/'inputs.npz';np.savez_compressed(model,**packet)
    pred=replay(packet)
    with np.load(model) as z:again=replay(z)
    np.testing.assert_array_equal(pred,again)
    csv=dst/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=pred>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=pred,reload_probability=again)).to_csv(dst/'test_probabilities.csv',index=False)
    check=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert not any(json.loads(v.read_text()).get('file_sha256')==check['sha256'] for v in (ROOT/'reports').glob('*/online_attempts/*.json'))
    version=NAME.removeprefix('proposal_')
    for folder in (dst,ROOT/'reports'/NAME):
        write(folder/'manifest.json',dict(**check,version=version,training_rows=n,parents={PARENT:digest},
              model_sha256=sha256(model),changed=int(((pred>=.5)!=b).sum()),reload_difference=0))
        write(folder/'selection.json',dict(version=version,**report))
    print(check,flush=True)


if __name__=='__main__':
    with threadpool_limits(2):run()
