"""Infer life-stage boundaries without outcome labels, then measure their incremental transport evidence."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, xlogy
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from joint_booking_interactions_n30 import OUT as BOOKING
from paired_view_interactions_n28 import matrices
from three_tied_releases_n30 import data

OUT=ART/'nov30_learn_manifest_age_boundaries'
BANDS=7


def boundaries(age,traits,t,include_traits):
    t=t[age[t]>=0]
    max_year=int(age[t].max())+1
    hist=np.bincount(age[t],minlength=max_year)
    events=np.zeros((max_year,traits.shape[1]))
    np.add.at(events,age[t],traits[t])
    prefix=np.r_[0,hist.cumsum()]
    cumulative=np.vstack([np.zeros(traits.shape[1]),events.cumsum(0)])
    best=np.full((BANDS+1,max_year+1),-np.inf);best[0,0]=0.
    prev=np.full(best.shape,-1,int)
    ends=np.arange(max_year+1)
    for end in range(1,max_year+1):
        starts=ends[:end]
        count=prefix[end]-prefix[starts]
        # Piecewise-constant age density; the Poisson constant independent of
        # segment boundaries drops out. Add average Bernoulli profile likelihood.
        score=xlogy(count,count/(end-starts))
        if include_traits:
            pos=cumulative[end]-cumulative[starts]
            p=(pos+1)/(count[:,None]+2)
            score+=np.sum(xlogy(pos,p)+xlogy(count[:,None]-pos,1-p),axis=1)/traits.shape[1]
        score=np.where(count>=20,score,-np.inf)
        for k in range(1,BANDS+1):
            candidate=best[k-1,starts]+score
            j=int(np.argmax(candidate))
            best[k,end]=candidate[j];prev[k,end]=j
    assert np.isfinite(best[BANDS,max_year])
    edges=[];end=max_year
    for k in range(BANDS,1,-1):
        end=prev[k,end];edges.append(end)
    return np.array(sorted(edges),int)


def offset(age,edges,interact,base,y,cal,q):
    idx=np.searchsorted(edges,age,side='right')
    features=np.eye(len(edges)+1)[idx,:,None]*interact[:,None,:]
    x=features.reshape(len(age),-1);keep=cal[age[cal]>=0]
    ref=x[keep];z=base[keep]
    def loss(w):
        l=z+ref@w
        return np.sum(np.logaddexp(0,l)-y[keep]*l)+5*w@w, ref.T@(expit(l)-y[keep])+10*w
    res=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    if not res.success:raise RuntimeError(res.message)
    return base[q]+np.where(age[q]>=0,x[q]@res.x,0.)


def fit(x,age,traits,terms,y,g,t,q):
    assert not np.isin(g[t],g[q]).any()
    fits=[];cuts=[]
    for a,c in GroupKFold(2,shuffle=True,random_state=31379).split(t,groups=g[t]):
        tr,cal=t[a],t[c]
        assert not np.isin(g[tr],g[cal]).any()
        rows=np.r_[cal,q]
        model=tree().fit(x[tr],y[tr])
        prior=np.zeros(len(x));prior[rows]=model.predict(x[rows],raw_score=True)
        active=age[tr][age[tr]>=0]
        equal=np.unique(np.quantile(active,np.arange(1,BANDS)/BANDS,method='nearest'))
        hist=boundaries(age,traits,tr,False)
        joint=boundaries(age,traits,tr,True)
        cuts.append(np.stack([hist,joint]))
        fits.append(np.column_stack([prior[q],*[offset(age,e,terms,prior,y,cal,q) for e in (equal,hist,joint)]]))
    return np.stack(fits,axis=1),np.stack(cuts)


def rules(raw,parent,conf):
    signed=raw*np.where(parent,-1.,1.)[:,None,None]
    prior,equal,hist,profile=signed.mean(1).T
    both=(hist>0)&(profile>0)
    stable=(signed[:,:,2:]>0).all(axis=(1,2))
    lift=np.minimum(hist,profile)-np.maximum(prior,equal)
    return dict(any_band=profile>0,both_disagree=both,learned_crossing=both&(prior<=0)&(equal<=0),
                incremental=both&(lift>conf),all_fits=stable&(lift>conf))


def run():
    frame,y,g,ids,folds,conf,base,masks,solo,same=data();n=len(y)
    age=frame.Age.fillna(-1).to_numpy(int)
    fees=frame[FEES].fillna(0).to_numpy()
    paid=fees.max(1)>0
    personal=paid&np.isin(fees.argmax(1),[0,3,4])
    sleep=frame.CryoSleep.eq(True).fillna(False).to_numpy(bool)
    traits=np.c_[paid,solo,sleep,frame.VIP.eq(True).fillna(False),frame.HomePlanet.eq('Europa').fillna(False)].astype(float)
    cat=pd.get_dummies(frame[['HomePlanet','CryoSleep','Destination','VIP']].astype('string').fillna('?'),dtype=float).to_numpy()
    _,bill,berth,party=matrices(frame)
    x=np.c_[cat,bill,berth,party]
    group=frame.PassengerId.str[:4].to_numpy()
    terms=np.c_[np.ones(len(ids)),cat,solo,paid,personal]
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);blind=z['blind']
    OUT.mkdir(exist_ok=True);report={}
    for tag,fold in folds.items():
        raw=np.zeros((len(ids),2,4));cut_records=[]
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(ids))
            path=OUT/(f'{tag}_{k}.npz' if k<8 else 'test.npz')
            if not path.exists():
                scores,cuts=fit(x,age,traits,terms,y,group,t,q)
                np.savez_compressed(path,t=t,ids=ids[q],labels=y[t],scores=scores,cuts=cuts)
            with np.load(path) as z:
                for key,v in [('t',t),('ids',ids[q]),('labels',y[t])]:np.testing.assert_array_equal(z[key],v)
                raw[q]=z['scores'];cut_records.extend(z['cuts'].tolist())
        p=base[tag];results={}
        for key,edit in rules(raw,p,conf).items():
            flag=edit&same[tag]&(age>=0)
            results[key]={s:count(flag[:n],m,p[:n]!=y) for s,m in dict(all=masks[tag]['all'],six_unreached=blind[:n],
                new_orders=masks[tag]['new_orders']).items()}
            results[key]['test']=int(flag[n:].sum())
        report[tag]=dict(results=results,boundaries=cut_records)
        print(tag,[(k,v['all'],v['six_unreached'],v['test']) for k,v in results.items()],flush=True)
    report['method']='With no transport labels, partition integer ages into seven segments maximizing count likelihood and, optionally, a profile likelihood for passenger traits. Compare an age-blind model and equally occupied bands. Fit band-specific outcome log-odds offsets on different orders from the age-blind model and boundary search. Missing ages receive a zero offset; 20 observed ages per segment required. Two growth-calibration rotations per outer split.'
    (ROOT/'reports/nov23_matched_learning_curve/learn_manifest_age_boundaries_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
