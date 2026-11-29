"""Isolate three-way dependence of transport and two billing observations while preserving every pair margin."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, FEES, count, tree
from coupled_service_champion_n29 import data
from coupled_service_families_n29 import design

EVEN=np.array([1,-1,-1,1,-1,1,1,-1.])


def pair_projection(p):
    # Every binary cube sharing all three pairwise margins lies on this line.
    lo=-p[:,EVEN>0].min(1)
    hi=p[:,EVEN<0].min(1)
    for _ in range(48):
        mid=(lo+hi)/2
        v=p+mid[:,None]*EVEN
        interaction=np.log(v.clip(1.e-300))@EVEN
        lo=np.where(interaction<0,mid,lo)
        hi=np.where(interaction<0,hi,mid)
    projected=(p+((lo+hi)/2)[:,None]*EVEN).reshape(-1,2,2,2)
    for axis in [1,2,3]:
        np.testing.assert_allclose(projected.sum(axis),p.reshape(-1,2,2,2).sum(axis),atol=1.e-11)
    return projected.reshape(-1,8)


def observed(amount,t):
    ret=amount[:,[1,2]].sum(1)
    per=amount[:,[0,3,4]].sum(1)
    total=ret+per
    return [
        (ret>0,per>0),
        (total>np.median(total[t][total[t]>0]),(amount>0).sum(1)>=2),
        (ret>np.median(ret[t][ret[t]>0]),per>np.median(per[t][per[t]>0]))
    ]


def odds(p,cell):
    i=np.arange(len(cell))
    return np.log(p[i,4+cell]/p[i,cell])


def fit(x,amount,y,t,q):
    prior=tree().fit(x[t],y[t]).predict_proba(x[q])[:,1]
    result=[]
    for a,b in observed(amount,t):
        cell=2*a.astype(int)+b
        joint=tree().fit(x[t],4*y[t].astype(int)+cell[t])
        pp=np.full((len(q),8),1e-7)
        pp[:,joint.classes_]+=joint.predict_proba(x[q])
        joint_model=pp/pp.sum(1,keepdims=True)
        conditional=tree().fit(np.c_[x[t],y[t]],cell[t])
        parts=[]
        for c in [False,True]:
            cp=np.full((len(q),4),1.e-7)
            cp[:,conditional.classes_]+=conditional.predict_proba(np.c_[x[q],np.full(len(q),c)])
            cp/=cp.sum(1,keepdims=True)
            parts.append(cp*(prior if c else 1-prior)[:,None])
        by_condition=np.column_stack(parts)
        scores=[]
        for p in [joint_model,by_condition]:
            actual=odds(p,cell[q])
            control=odds(pair_projection(p),cell[q])
            scores.append(np.c_[actual,actual-control])
        result.append(np.stack(scores,axis=1))
    return np.stack(result,axis=1)


def policies(scores,b,conf):
    sign=np.where(b,-1.,1.)[:,None,None]
    opinion=scores[:,:,:,0]*sign
    delta=scores[:,:,:,1]*sign
    both=(opinion>0).all(2)&(delta>conf[:,None,None]).all(2)
    return dict(occurrence=both[:,0],intensity_and_count=both[:,1],high_amounts=both[:,2],
                any=both.any(1),two_states=both.sum(1)>=2,
                pooled=(opinion.mean(1)>0).all(1)&(delta.mean(1)>conf[:,None]).all(1))


def run():
    f,y,g,ids,folds,conf,base,masks,solo=data()
    n=len(y)
    x,_=design(f)
    amount=f[FEES].fillna(0).to_numpy()
    report,cache={},{}
    for tag,fold in folds.items():
        raw=np.empty((len(f),3,2,2))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(f))
            assert not np.isin(g[t],f.PassengerId.iloc[q].str[:4]).any()
            if k==8 and tag=='ordered':
                raw[q]=cache['random'][q]
            else:
                raw[q]=fit(x,amount,y,t,q)
        result={}
        for name,action in policies(raw,base[tag],conf).items():
            row={s:count(action[:n],m,base[tag][:n]!=y) for s,m in masks[tag].items()}
            row['test']=int(action[n:].sum())
            result[name]=row
        report[tag]=result
        cache[tag]=raw
        print(tag,[(k,v['all'],v['hard'],v['test']) for k,v in result.items()],flush=True)
    out=ART/'nov29_pure_service_interaction'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'aligned.npz',ids=ids,y=y,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/pure_service_interaction.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
