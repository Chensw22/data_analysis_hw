"""Marginalize a discriminative transport classifier over likely service assignments within each family."""
import json
from itertools import permutations,product

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count,tree
from audit_remaining_mixed_receipt_votes_n30 import populations
from four_tied_releases_n30 import data
from joint_split_search_n30 import OUT as SEARCH
from paired_view_interactions_n28 import matrices
from route_consensus_age_receipt_n30 import membership

OUT=ART/'nov30_integrate_service_assignments'
REPORT=ROOT/'reports/nov23_matched_learning_curve/integrate_service_assignments_n30.json'
ORDERS=np.array([a+b for a,b in product(permutations((0,1)),permutations((2,3,4)))])
SEED=39511


def design(f):
    reg,_,berth,party=matrices(f)
    amount=f[FEES].to_numpy()[:,[1,2,0,3,4]]
    mixed=(amount[:,:2]>0).any(1)&(amount[:,2:]>0).any(1)
    actual=np.where(np.isfinite(amount),np.log1p(np.nan_to_num(amount)),-1.)
    sorted_amounts=np.c_[np.sort(actual[:,:2],axis=1),np.sort(actual[:,2:],axis=1)]
    orbit=sorted_amounts[:,ORDERS]
    same=(orbit==actual[:,None])
    assert same.all(2).any(1).all()
    match=np.stack([same[:,:,:2].all(2),same[:,:,2:].all(2)],axis=2)
    return np.c_[reg,berth,party,sorted_amounts],actual,orbit,match,mixed


def fit(context,actual,orbit,match,y,g,t,q):
    assert not np.isin(g[t],g[q]).any()
    # Ties have multiple equivalent permutations. The canonical first index labels
    # a unique observed allocation; posterior mass on equivalent arrays is pooled by averaging.
    key=match.all(2).argmax(1)
    choices=tree().set_params(n_estimators=110,min_child_samples=40).fit(context[t],key[t])
    weight=np.full((len(q),len(ORDERS)),.01/len(ORDERS))
    weight[:,choices.classes_]+=.99*choices.predict_proba(context[q])
    outcome=tree().fit(np.c_[context[t],actual[t]],y[t])
    qq=np.repeat(q,len(ORDERS));permuted=orbit[q].reshape(len(qq),5)
    pred=outcome.predict_proba(np.c_[context[qq],permuted])[:,1].reshape(len(q),len(ORDERS))
    actual_pred=pred[np.arange(len(q)),key[q]]
    np.testing.assert_allclose(actual_pred,outcome.predict_proba(np.c_[context[q],actual[q]])[:,1])
    def conditional(mask,prior):
        mix=prior*mask
        return (mix*pred).sum(1)/mix.sum(1)
    vals=[actual_pred,pred.mean(1),np.sum(weight*pred,axis=1)]
    for j in (0,1):
        vals.append(conditional(match[q,:,j],weight))
    anonymous=tree().fit(context[t],y[t]).predict_proba(context[q])[:,1]
    return np.column_stack([*vals,anonymous])


def changes(v,b,conf,region):
    raw,uniform,weighted,keep_retail,keep_personal,anonymous=logit(v.clip(.001,.999)).T
    return {k:region&flag for k,flag in dict(weighted=weighted>0,anonymous=anonymous>0,
             marginal_crossing=(weighted>0)&(raw<=0),shared_crossing=(weighted>0)&(anonymous>0)&(raw<=0),
             contextual_only=(weighted>0)&(uniform<=0)&(raw<=0),
             wrong_personal_identity=(keep_retail>0)&(keep_personal<=0)&(raw<=0),
             wrong_retail_identity=(keep_personal>0)&(keep_retail<=0)&(raw<=0),
             large_adjustment=(weighted>0)&(anonymous>0)&(weighted-raw>conf)).items()}


def run():
    f,y,_,ids,folds,conf,base,masks,solo,same=data()
    n=len(y);g=f.PassengerId.str[:4].to_numpy();idx=pd.Index(ids)
    x,actual,orbit,match,mixed=design(f)
    original,recovered=populations(f,y,ids,folds,conf,base,solo,same)
    remaining=original&~recovered.any(1)
    b=base['random']
    region=mixed&~b&same['random']&same['ordered']&(b==base['ordered'])
    extra=np.full(n,-1,int)
    for k,(_,h) in enumerate(GroupKFold(8,shuffle=True,random_state=SEED).split(g[:n],groups=g[:n])):extra[h]=k
    testfold=membership(g[n:],str(SEED),g[:n],extra)
    flags={};report={}
    OUT.mkdir(exist_ok=True)
    for tag,fold in dict(**folds,extra=extra).items():
        score=np.full((len(ids),6),np.nan)
        for k in range(8):
            t=np.flatnonzero((fold!=k)&mixed[:n])
            if tag in folds:
                with np.load(SEARCH/f'{tag}_{k}.npz') as z:q=idx.get_indexer(z['ids'])
            else:q=np.r_[np.flatnonzero(fold==k),n+np.flatnonzero(testfold==k)]
            assert (q>=0).all()
            np.testing.assert_array_equal(q[q<n],np.flatnonzero(fold==k))
            q=q[mixed[q]]
            path=OUT/f'{tag}_{k}.npz'
            if not path.exists():
                val=fit(x,actual,orbit,match,y,g,t,q)
                np.savez_compressed(path,t=t,labels=y[t],ids=ids[q],scores=val)
            with np.load(path) as z:
                for key,v in [('ids',ids[q]),('t',t),('labels',y[t])]:np.testing.assert_array_equal(z[key],v)
                score[q]=z['scores']
        assert np.isfinite(score[mixed]).all()
        flags[tag]=changes(score,b,conf,region)
    bank=list(flags.values())
    flags['majority']={k:np.stack([v[k] for v in bank]).sum(0)>=2 for k in bank[0]}
    for tag,plans in flags.items():
        rows={}
        for k,v in plans.items():
            rows[k]={zone:count(v[:n],mask,y!=b[:n]) for zone,mask in dict(all=masks['random']['all'],
                     fresh=masks['random']['new_orders'],mixed199=original,mixed178=remaining).items()}
            rows[k]['test']=int(v[n:].sum())
        report[tag]=rows
        print(tag,[(k,v['all'],v['mixed178'],v['test']) for k,v in rows.items()],flush=True)
    report['method']='Preserve the sorted amounts within retail and personal services. Estimate the probability of the observed allocation to specific services using manifest and sorted amounts alone, including an explicit missing-amount code. Evaluate a supervised outcome model over all 12 allocations; average uniformly, with learned weights, or conditional on retaining each family in turn. Compare against the actual receipt and a directly trained anonymous baseline. Three whole-order fits produce corresponding test predictions. Only mixed receipts on which the four incumbent files predict non-transport can be changed.'
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
