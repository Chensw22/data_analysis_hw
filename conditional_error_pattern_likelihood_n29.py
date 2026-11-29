"""Fit exact conditional probabilities for all 16 joint error patterns of four input views."""
import json
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from complementary_error_coverage_n29 import load
from shared_view_failure_state_n29 import OUT as PREVIOUS,design,feature_pack,held_views
from tied_cabin_age_releases_n29 import data

STATES=((np.arange(16)[:,None] & (2**np.arange(4)))!=0).astype(float)*2-1
PAIRS=np.stack([STATES[:,i]*STATES[:,j] for i,j in combinations(range(4),2)],axis=1)
HIGH=np.stack([STATES[:,c].prod(1) for size in (3,4) for c in combinations(range(4),size)],axis=1)


def fit_distribution(x,context,errors,high):
    columns=[STATES,PAIRS]+([HIGH] if high else [])
    inputs=[x,context]+([context] if high else [])
    sizes=[a.shape[1]*b.shape[1] for a,b in zip(inputs,columns,strict=True)]
    bounds=np.cumsum([0,*sizes])
    regularization=np.repeat([10.,34.,65.][:len(inputs)],sizes)
    code=errors.astype(int)@(2**np.arange(4))
    observed=np.eye(16)[code]
    def terms(vec,designs):
        return sum(a@vec[i:j].reshape(a.shape[1],b.shape[1])@b.T for a,b,i,j in zip(designs,columns,bounds[:-1],bounds[1:],strict=True))
    def objective(vec):
        z=terms(vec,inputs)
        norm=logsumexp(z,axis=1)
        diff=np.exp(z-norm[:,None])-observed
        grad=np.concatenate([(a.T@(diff@b)).ravel() for a,b in zip(inputs,columns,strict=True)])
        loss=(norm-z[np.arange(len(z)),code]).sum()+.5*regularization@(vec*vec)
        return loss,grad+regularization*vec
    fit=minimize(objective,np.zeros(sum(sizes)),jac=True,method='L-BFGS-B',options={'maxiter':300,'ftol':1.e-8})
    if not fit.success:
        raise RuntimeError(fit.message)
    def evaluate(xq,cq,err):
        qs=[xq,cq]+([cq] if high else [])
        z=terms(fit.x,qs)
        key=err.astype(int)@(2**np.arange(4))
        return z[np.arange(len(z)),key]-logsumexp(z,axis=1)
    return evaluate


def patterns(context,qcontext,inner,query,y):
    x=feature_pack(context,inner)
    c=np.c_[np.ones(len(context)),context[:,0],context[:,3],context[:,-1]]
    cq=np.c_[np.ones(len(qcontext)),qcontext[:,0],qcontext[:,3],qcontext[:,-1]]
    prior=LogisticRegression(C=.4,solver='newton-cholesky').fit(x,y)
    densities=[]
    for cls in (False,True):
        mask=y==cls
        err=(inner[mask]>=.5)!=cls
        densities.append([fit_distribution(x[mask],c[mask],err,higher) for higher in (False,True)])
    result=[]
    for p in query.transpose(1,0,2):
        xq=feature_pack(qcontext,p)
        base=prior.decision_function(xq)
        odds=[]
        for j in range(2):
            ll=[densities[i][j](xq,cq,(p>=.5)!=bool(i)) for i in range(2)]
            odds.append(base+ll[1]-ll[0])
        result.append(np.column_stack(odds))
    return np.stack(result,axis=1)


def policies(raw,old,b,conf):
    sign=np.where(b,-1.,1.)[:,None]
    pair=raw[:,:,0]*sign
    full=raw[:,:,1]*sign
    latent=old[:,:,1]*sign
    return dict(pair=pair.mean(1)>0,full=full.mean(1)>0,agrees_with_latent=(full.mean(1)>0)&(latent.mean(1)>0),
                above_latent=(full.mean(1)>0)&((full-latent).mean(1)>conf),
                high_order=(full.mean(1)>0)&((full-pair).mean(1)>conf),
                stable_high=((full>0)&(full-pair>conf[:,None])).all(1))


def run():
    f,y,g,ids,folds,conf,base,masks,solo,agreed=data()
    groups=f.PassengerId.str[:4].to_numpy()
    n=len(y)
    views,context=design(f,solo)
    report,cache={},{}
    for tag,fold in folds.items():
        raw=np.empty((len(f),3,2))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(f))
            assert not np.isin(g[t],groups[q]).any()
            if tag=='ordered' and k==8:
                raw[q]=cache['random'][q]
                continue
            inner,p=held_views(views,y,groups,t,q)
            name=f'{tag}_{k}.npz' if k<8 else 'test.npz'
            with np.load(PREVIOUS/name) as z:
                np.testing.assert_array_equal(z['ids'],ids[q])
                np.testing.assert_allclose(z['views'],p,atol=1e-7)
            raw[q]=patterns(context[t],context[q],inner,p,y[t])
        cache[tag]=raw
        b=base[tag]
        old=load('shared_view_failure_state',tag,ids,y)
        rows={}
        for name,flag in policies(raw,old,b,conf).items():
            flag=flag&agreed[tag]
            row={s:count(flag[:n],m,b[:n]!=y) for s,m in masks[tag].items()}
            row['test']=int(flag[n:].sum())
            rows[name]=row
        report[tag]=rows
        print(tag,[(s,v['all'],v['hard'],v['test']) for s,v in rows.items()],flush=True)
    dst=ART/'nov29_conditional_error_pattern_likelihood'
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst/'aligned.npz',ids=ids,y=y,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/conditional_error_pattern_likelihood.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
