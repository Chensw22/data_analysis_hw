"""Estimate joint probabilities for observed bill tiers with one continuous passenger spending factor."""
import json

import numpy as np
import pandas as pd
from scipy.special import ndtr,ndtri
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count,tree
from joint_split_search_n30 import OUT as SEARCH
from locate_unrecovered_passengers_n30 import inventory
from paired_view_interactions_n28 import matrices
from three_tied_releases_n30 import data

OUT=ART/'nov30_shared_receipt_intensity'
REPORT=ROOT/'reports/nov23_matched_learning_curve/shared_receipt_intensity_n30.json'
NODES,WEIGHTS=np.polynomial.hermite.hermgauss(21)
NODES*=np.sqrt(2)
WEIGHTS/=np.sqrt(np.pi)


def interval(prob,codes):
    # Convert tree probabilities into thresholds for a standardized latent normal score.
    cum=np.concatenate([np.zeros_like(prob[:,:,:1]),prob.cumsum(2)],axis=2)
    cum[:,:,-1]=1.
    i=codes.clip(0)[:,:,None]
    lo=ndtri(np.take_along_axis(cum,i,axis=2)[:,:,0].clip(0,1))
    hi=ndtri(np.take_along_axis(cum,i+1,axis=2)[:,:,0].clip(0,1))
    return np.where(codes<0,-np.inf,lo),np.where(codes<0,np.inf,hi)


def axis(lo,hi):
    # Expected latent score given the observed interval; missing bills have no residual.
    mass=ndtr(hi)-ndtr(lo)
    mean=(np.exp(-.5*lo**2)-np.exp(-.5*hi**2))/(np.sqrt(2*np.pi)*mass.clip(.000001))
    centered=mean-mean.mean(0)
    cov=centered.T@centered/len(mean)
    sd=np.sqrt(cov.diagonal()).clip(.03)
    corr=cov/np.outer(sd,sd)
    vals,vec=np.linalg.eigh(corr)
    v=vec[:,-1]*np.sqrt(max(vals[-1]-1,0))
    return v/np.maximum(abs(v).max(),1.)


def logmass(lo,hi,loading):
    scale=np.sqrt(1-loading**2)
    total=np.zeros(len(lo))
    for node,w in zip(NODES,WEIGHTS,strict=True):
        shift=node*loading
        cond=ndtr((hi-shift)/scale)-ndtr((lo-shift)/scale)
        total+=w*cond.prod(1)
    return np.log(total.clip(1e-15))


def select(lo,hi):
    v=axis(lo,hi)
    fits=[v*strength for strength in (0.,.4,.65,.85)]
    # On calibration bookings choose the item loadings before predicting held passengers.
    return max(fits,key=lambda u:logmass(lo,hi,u).sum())


def marginal(x,fees,y,t,idx):
    cuts=np.nanmedian(np.where(fees[t]>0,fees[t],np.nan),axis=0)
    code=np.where(np.isfinite(fees),(fees>0).astype(int)+(fees>cuts).astype(int),-1)
    probs=[]
    for j in range(5):
        tr=t[code[t,j]>=0]
        m=tree().set_params(n_estimators=75).fit(np.c_[x[tr],y[tr]],code[tr,j])
        np.testing.assert_array_equal(m.classes_,[0,1,2])
        probs.append([m.predict_proba(np.c_[x[idx],np.full(len(idx),b)]) for b in [False,True]])
    return np.stack(probs,axis=2),code[idx]


def fit(x,fees,y,g,t,q):
    result=[]
    for a,b in GroupKFold(2,shuffle=True,random_state=39227).split(t,groups=g[t]):
        grow,cal=t[a],t[b]
        assert not np.isin(g[grow],g[np.r_[cal,q]]).any() and not np.isin(g[cal],g[q]).any()
        ix=np.r_[cal,q];c=len(cal)
        prior=tree().fit(x[grow],y[grow]).predict(x[q],raw_score=True)
        prob,codes=marginal(x,fees,y,grow,ix)
        assert prob.shape==(2,len(ix),5,3)
        bounds=[interval(v,codes) for v in prob]
        actual=[np.concatenate([bounds[int(cl)][k][:c][y[cal]==cl] for cl in [False,True]]) for k in [0,1]]
        pooled=select(*actual)
        scores=np.broadcast_to(prior[:,None],(len(q),3)).copy()
        for label,(lo,hi) in enumerate(bounds):
            observed=y[cal]==label
            specific=select(lo[:c][observed],hi[:c][observed])
            for j,v in enumerate([np.zeros(5),pooled,specific]):
                scores[:,j]+=(2*label-1)*logmass(lo[c:],hi[c:],v)
        result.append(scores)
    return np.stack(result,axis=1)


def run():
    f,y,_,ids,folds,conf,parents,masks,solo,same=data()
    n=len(y)
    group=f.PassengerId.str[:4].to_numpy()
    fees=f[FEES].to_numpy()
    reg,_,berth,party=matrices(f)
    x=np.c_[reg,berth,party,~np.isfinite(fees)]
    zero=(fees==0).all(1)
    mixed=(fees[:,[1,2]]>0).any(1)&(fees[:,[0,3,4]]>0).any(1)
    silent,covered=inventory(f,y,ids,folds,conf,parents)
    remaining=silent&~covered
    idx=pd.Index(ids)
    OUT.mkdir(exist_ok=True)
    flags={};report={}
    for tag,fold in folds.items():
        scores=np.full((len(f),2,3),np.nan)
        for k in range(8):
            t=np.flatnonzero(fold!=k)
            with np.load(SEARCH/f'{tag}_{k}.npz') as z:
                q=idx.get_indexer(z['ids'])
                assert (q>=0).all()
                np.testing.assert_array_equal(q[q<n],np.flatnonzero(fold==k))
            path=OUT/f'{tag}_{k}.npz'
            if not path.exists():
                raw=fit(x,fees,y,group,t,q)
                np.savez_compressed(path,ids=ids[q],t=t,y=y[t],scores=raw)
            with np.load(path) as z:
                for key,v in [('ids',ids[q]),('t',t),('y',y[t])]:np.testing.assert_array_equal(z[key],v)
                scores[q]=z['scores']
        assert np.isfinite(scores).all()
        b=parents[tag]
        signed=scores*np.where(b,-1.,1.)[:,None,None]
        independent,pooled,separate=signed.mean(1).T
        shared=(separate>0)&(pooled>0)
        proposals=dict(direct=separate>0,shared=shared,dependence_crossing=shared&(independent<=0),
                       exceeds_parent=shared&(np.minimum(separate,pooled)-independent>conf),
                       unequal_loadings=(separate>0)&(pooled<=0)&(separate-pooled>conf))
        flags[tag]={k:v&same[tag] for k,v in proposals.items()}
    flags['repeat']={k:v&flags['ordered'][k]&(parents['random']==parents['ordered']) for k,v in flags['random'].items()}
    for tag,choices in flags.items():
        key='random' if tag=='repeat' else tag
        b=parents[key]
        areas=dict(all=masks[key]['all'],remaining=remaining,zero_remaining=remaining&zero[:n]&b[:n],
                   mixed_remaining=remaining&mixed[:n]&~b[:n],fresh=masks[key]['new_orders'])
        rows={}
        for name,v in choices.items():
            rows[name]={k:count(v[:n],mask,b[:n]!=y) for k,mask in areas.items()}
            rows[name]['test']=int(v[n:].sum())
        report[tag]=rows
        print(tag,[(k,v['all'],v['remaining'],v['test']) for k,v in rows.items()],flush=True)
    report['method']=('Predict three spending-tier marginal probabilities for each service under each transport hypothesis. '
                     'Threshold a shared standardized Gaussian factor to obtain ordinal joint probabilities by quadrature. '
                     'Missing fields integrate out exactly. Estimate loadings from calibration-booking residuals, with '
                     'one shared or two outcome-specific dependence structures, then compare to the same margins under '
                     'independence. Swap growth and calibration orders. Test predictions use actual booking-held fits.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
