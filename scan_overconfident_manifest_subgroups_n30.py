"""Search for feature pairs with excess mistakes, then estimate their risk on disjoint bookings."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from dissent_likelihood_transfer_n27 import splits
from joint_booking_interactions_n30 import OUT as BOOKING
from map_broad_rescue_overlap_n30 import opinion_panels
from three_tied_releases_n30 import data


def fields(frame,solo,conf,b):
    cabin=frame.Cabin.str.split('/',expand=True)
    vals=frame[FEES].fillna(0).to_numpy()
    paid=vals.max(1)>0;lead=np.where(paid,vals.argmax(1),-1)
    age=np.where(frame.Age.isna(),-1,np.digitize(frame.Age,[5,13,18,30,50,66]))
    family=(vals[:,[0,3,4]]>0).any(1).astype(int)+2*(vals[:,[1,2]]>0).any(1).astype(int)
    cols=dict(origin=frame.HomePlanet,sleep=frame.CryoSleep,route=frame.Destination,deck=cabin[0],side=cabin[2],age=age,
              solo=solo,positive_items=(vals>0).sum(1),largest=lead,service_family=family,direction=b,
              confidence=np.digitize(conf,[.4,1,2,3.5]),missing=frame.isna().drop(columns=['Transported','Name'],errors='ignore').sum(1).clip(upper=2))
    return list(cols),np.column_stack([pd.factorize(pd.Series(col).astype('string').fillna('?'),sort=True)[0] for col in cols.values()])


def choices(size):
    eye=np.eye(size,dtype=int)
    return np.array([*eye,*[eye[i]+eye[j] for i,j in combinations(range(size),2) if size>2]])


def search(x,t,residual,variance):
    sizes=x.max(0)+1
    sets=[choices(size) for size in sizes]
    best=(-np.inf,None)
    for i,j in combinations(range(x.shape[1]),2):
        a,b=sets[i],sets[j]
        cell=x[t,i]*sizes[j]+x[t,j]
        def tab(weights):
            bins=np.bincount(cell,weights=weights,minlength=sizes[i]*sizes[j]).reshape(sizes[i],sizes[j])
            return a@bins@b.T
        support=tab(None);obs=tab(residual);var=tab(variance)
        statistic=np.where((support>=12)&(support<len(t)/2),obs/np.sqrt(var+2),-np.inf)
        k,l=np.unravel_index(np.argmax(statistic),statistic.shape)
        if statistic[k,l]>best[0]:
            best=(statistic[k,l],(i,j,a[k],b[l]))
    return best[1]


def match(x,rows,rule):
    i,j,a,b=rule
    return (a[x[rows,i]]&b[x[rows,j]]).astype(bool)


def fit(x,t,cal,q,wrong,cell):
    # Baseline risk uses only the discovery orders. Hold the error-rate baseline
    # fixed in both searches, including the within-confidence permutation control.
    counts=np.bincount(cell[t],minlength=10)
    sums=np.bincount(cell[t],weights=wrong[t],minlength=10)
    prior=(sums+8*wrong[t].mean())/(counts+8)
    mu=prior[cell]
    truth=wrong[t].astype(float)
    shuffled=truth.copy();rng=np.random.default_rng(31451)
    for c in np.unique(cell[t]):
        take=cell[t]==c;shuffled[take]=rng.permutation(shuffled[take])
    out=[]
    for labels in (truth,shuffled):
        rule=search(x,t,labels-mu[t],mu[t]*(1-mu[t]))
        train=cal[match(x,cal,rule)]
        matched=match(x,q,rule)
        if len(train):
            observed=(wrong[train].sum()+8*mu[train].mean())/(len(train)+8)
            lift=logit(np.clip(observed,.001,.999))-logit(np.clip(mu[train].mean(),.001,.999))
        else:
            observed=0.;lift=0.
        out.append(np.c_[matched, matched*observed, np.where(matched,expit(logit(mu[q])+lift),mu[q])])
    return np.column_stack([mu[q],*out])


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same=data();n=len(y);outer=folds['random']
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);blind=z['blind']
    paid=f[FEES].gt(0).any(axis=1).to_numpy()
    _,votes=opinion_panels(f,y,ids,folds,base,blind,paid)
    silent=blind[:n]&~votes[0][:n].any(1)&~votes[1][:n].any(1)
    assert (silent&(base['random'][:n]!=y)).sum()==554
    groups=f.PassengerId.str[:4].to_numpy()
    ut=np.unique(groups[n:]);routes=dict(zip(ut,np.random.default_rng(31337).integers(0,32,len(ut))))
    test=np.array([routes[a] for a in groups[n:]])
    report={}
    for tag,mode in [('random','random'),('ordered','contiguous')]:
        b=base[tag];wrong=b[:n]!=y
        _,x=fields(f,solo,conf,b)
        cell=5*b.astype(int)+np.digitize(conf,[.4,1,2,3.5])
        inner=splits(g,outer,mode);res=np.zeros((len(ids),7))
        for k in range(8):
            for j in range(4):
                q=np.r_[np.flatnonzero(blind[:n]&(outer==k)&(inner==j)),
                        n+np.flatnonzero(blind[n:]&(test==4*k+j))]
                scores=[]
                for c in [(j+1)%4,(j+2)%4,(j+3)%4]:
                    t=np.flatnonzero(blind[:n]&(outer==k)&(inner!=j)&(inner!=c))
                    cal=np.flatnonzero(blind[:n]&(outer==k)&(inner==c))
                    assert not np.isin(groups[t],groups[np.r_[cal,q]]).any() and not np.isin(groups[cal],groups[q]).any()
                    scores.append(fit(x,t,cal,q,wrong,cell))
                res[q]=np.mean(scores,axis=0)
        base_r,hit,emp,risk,_,null_emp,null_risk=res.T
        check={'any_selected':hit>0,'all_selected':hit==1,'calibrated_majority':emp>.5,
               'conditional_risk':(risk>.5)&(base_r<=.5),'real_not_shuffled':(risk>.5)&(null_risk<=.5)&(base_r<=.5)}
        rows={}
        for key,flag in check.items():
            flag &=blind
            rows[key]=dict(six_unreached=count(flag[:n],blind[:n],wrong),silent=count(flag[:n],silent,wrong),
                           fresh=count(flag[:n],masks[tag]['new_orders'],wrong),test=int(flag[n:].sum()))
        report[tag]=rows
        print(tag,rows,flush=True)
    report['method']='On the six-method blind population scan every pair of manifest fields, allowing one or two values of each field, for excess error relative to incumbent confidence and direction. Choose on two quarters of bookings within the common archived outer fold, learn its absolute error or odds adjustment on a third and evaluate on the fourth. Rotate calibration. Compare permuted discovery labels within baseline-risk cells. No held passenger outcome is used to estimate the subgroup risk applied to them. Secondary protocols reuse historical base scores.'
    (ROOT/'reports/nov23_matched_learning_curve/scan_overconfident_manifest_subgroups_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
