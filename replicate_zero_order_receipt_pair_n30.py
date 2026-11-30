"""Replicate a joint objection from peer receipts and the residualized receipt contrast on a third partition."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from cabin_basket_champion_n29 import NAME as PARENT, source
from combine_order_and_receipt_exceptions_n30 import merged
from group_receipt_posterior_n30 import fields, integrate, learn
from locate_unrecovered_passengers_n30 import inventory
from orthogonal_receipt_contrast_n30 import outcome_contrast
from paired_view_interactions_n28 import matrices
from route_consensus_age_receipt_n30 import membership
from three_tied_releases_n30 import data
from verify_zero_receipt_density_n29 import sha256, validate_submission, write

NAME='proposal_n30_zero_order_receipt_pair'
OUT=ART/'nov30_replicate_zero_order_receipt_pair'
SEED=39019


def fit_extra(f,y,g,ids,zero,mixed,eligible,seed=SEED):
    n=len(y)
    fold=np.empty(n,int)
    for k,(_,h) in enumerate(GroupKFold(8,shuffle=True,random_state=seed).split(g[:n],groups=g[:n])):
        fold[h]=k
    test_fold=membership(g[n:],str(seed),g[:n],fold)
    x,reg,_=fields(f)
    registration,fees,spatial,party=matrices(f)
    common=np.column_stack([registration,spatial,party])
    full=np.column_stack([common,fees])
    domain=zero|mixed
    result=np.zeros((len(f),2))
    OUT.mkdir(exist_ok=True)
    for k in range(8):
        t=np.flatnonzero(fold!=k)
        q=np.r_[np.flatnonzero(fold==k),n+np.flatnonzero(test_fold==k)]
        assert not np.isin(g[q],g[t]).any() and np.isin(g,g[q]).sum()==len(q)
        dest=q[eligible[q]]
        path=OUT/f'{seed}_{k}.npz'
        if not path.exists():
            new_t=t[domain[t]]
            new_q=q[domain[q]]
            contrast=outcome_contrast(common,full,mixed,y,new_t,new_q,g)[:,2]
            peer=[]
            for a,_ in GroupKFold(2,shuffle=True,random_state=38959).split(t,groups=g[t]):
                mod=learn(x,y,g,t[a])
                peer.append(integrate(x,g,q,reg,mod)[:,2])
            vals=np.column_stack([contrast[eligible[new_q]],np.mean(peer,axis=0)[eligible[q]]])
            np.savez_compressed(path,ids=ids[dest],t=t,labels=y[t],scores=vals)
        with np.load(path) as z:
            for key,v in [('ids',ids[dest]),('t',t),('labels',y[t])]:np.testing.assert_array_equal(z[key],v)
            result[dest]=z['scores']
    return result


def replay(z):
    parent=z['parent']
    change=z['eligible'] & (parent>=.5) & ((z['odds']<0).all(2).sum(0)>=2)
    return np.where(change,np.where(parent==.5,np.nextafter(.5,0),1-parent),parent)


def run():
    f,y,_,ids,folds,conf,base,masks,solo,same=data();n=len(y)
    costs=f[FEES];paid=costs.gt(0).to_numpy()
    zero=(~paid.any(1))&costs.notna().all(axis=1).to_numpy()
    mixed=paid[:,[1,2]].any(1)&paid[:,[0,3,4]].any(1)
    b=base['random'];known=masks['random']['all']
    eligible=zero&~solo&same['random']&same['ordered']&(b==base['ordered'])
    active=eligible&b
    scores=[]
    for tag,fold in folds.items():
        v=merged(ids,fold,tag,y,zero,mixed)[:,[0,3]]
        scores.append(np.where(eligible[:,None],v,0.))
    scores.append(fit_extra(f,y,f.PassengerId.str[:4].to_numpy(),ids,zero,mixed,eligible))
    odds=np.stack(scores)
    assert np.isfinite(odds[:,active]).all()
    votes=(odds<0).all(2)&active
    silent,rescued=inventory(f,y,ids,folds,conf,base)
    def summary(flag):
        return dict(all=count(flag[:n],known,y!=b[:n]),new_orders=count(flag[:n],masks['random']['new_orders'],y!=b[:n]),
                    remaining=count(flag[:n],silent&~rescued,y!=b[:n]),test=int(flag[n:].sum()))
    report={t:summary(v) for t,v in zip([*folds,str(SEED)],votes)}
    primary=summary(votes.sum(0)>=2)
    third=report[str(SEED)]['all']
    select=primary['test']>0 and primary['all']['fixed']>primary['all']['harmed'] and third['fixed']>=third['harmed']
    report.update(primary=primary,selected=select,rule='For complete all-zero receipts from multi-person orders which all three scored releases call transported, use one peer-receipt vote and one residualized-receipt vote. If both independently predict not transported in at least two of three full outer fits, change the label. Check nonnegative net on the third fit and positive net on the paired majority. The same labeled roster is reused under three allocations; this is not a fresh holdout.')
    write(ROOT/'reports/nov23_matched_learning_curve/replicate_zero_order_receipt_pair_n30.json',report)
    print(report,flush=True)
    if not select:return
    export(NAME,f,n,ids,b,eligible,odds,votes,report)


def export(name,f,n,ids,b,eligible,odds,votes,report):
    p,original,digest=source(PARENT,f.iloc[n:])
    np.testing.assert_array_equal(original,b[n:])
    dst=ART/name;dst.mkdir(exist_ok=True)
    packet=dict(ids=ids[n:],parent=p,eligible=eligible[n:],odds=odds[:,n:])
    path=dst/'inputs.npz'
    np.savez_compressed(path,**packet)
    pred=replay(packet)
    with np.load(path) as z:again=replay(z)
    np.testing.assert_array_equal(pred,again)
    np.testing.assert_array_equal((pred>=.5)!=original,votes[:,n:].sum(0)>=2)
    csv=dst/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=pred>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=pred,reload_probability=again)).to_csv(dst/'test_probabilities.csv',index=False)
    checked=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert not any(json.loads(v.read_text()).get('file_sha256')==checked['sha256'] for v in (ROOT/'reports').glob('*/online_attempts/*.json'))
    version=name.removeprefix('proposal_')
    for folder in [dst,ROOT/'reports'/name]:
        write(folder/'selection.json',dict(version=version,**report))
        write(folder/'manifest.json',dict(**checked,version=version,training_rows=n,parents={PARENT:digest},
              changed=int(((pred>=.5)!=original).sum()),model_sha256=sha256(path),reload_difference=0))


if __name__=='__main__':
    with threadpool_limits(1):run()
