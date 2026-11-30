"""Test whether the evidential value of a service pattern changes across data-derived age stages."""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from joint_booking_interactions_n30 import OUT as BOOKING
from learn_manifest_age_boundaries_n30 import boundaries
from paired_view_interactions_n28 import matrices
from three_tied_releases_n30 import data

OUT=ART/'nov30_spending_eligibility_by_life_stage'


def table(age,pattern,y,bank,query,cuts):
    stage=np.searchsorted(cuts,age,side='right')
    k=len(cuts)+1;stage[age<0]=k;k+=1
    # Each local class distribution has separate age and purchase profiles. Shrink
    # the joint cell toward their product with the mass of 18 reference travelers.
    cube=np.bincount((y[bank].astype(int)*k+stage[bank])*4+pattern[bank],minlength=2*k*4).reshape(2,k,4)
    values=[]
    for totals in cube:
        n=totals.sum()
        a=stage[query];p=pattern[query]
        prob_age=(totals.sum(1)+1)/(n+k)
        prob_pattern=(totals.sum(0)+1)/(n+4)
        independent=prob_age[a]*prob_pattern[p]
        joint=(totals[a,p]+18*independent)/(n+18)
        # All likelihoods are normalized before the forest mixture is averaged.
        values.append((n+.5)/(len(bank)+1)*np.c_[independent,joint])
    return np.stack(values,axis=1)


def fit(x,age,traits,pattern,y,g,t,q):
    assert not np.isin(g[t],g[q]).any()
    rotations=[]
    for grow,estimate in GroupKFold(2,shuffle=True,random_state=31409).split(t,groups=g[t]):
        a,b=t[grow],t[estimate]
        assert not np.isin(g[a],g[b]).any()
        stage=boundaries(age,traits,a,True)
        equal=np.unique(np.quantile(age[a][age[a]>=0],np.arange(1,7)/7,method='nearest'))
        forest=ExtraTreesRegressor(n_estimators=10,max_depth=3,min_samples_leaf=180,max_features=.7,random_state=31411,n_jobs=2)
        forest.fit(x[a],np.c_[np.eye(4)[pattern[a]],y[a]])
        observed=forest.apply(x[b]); held=forest.apply(x[q])
        acc=np.zeros((len(q),2,2,2))
        for j in range(held.shape[1]):
            for leaf in np.unique(held[:,j]):
                h=np.flatnonzero(held[:,j]==leaf);bank=b[observed[:,j]==leaf]
                if len(bank)<20:bank=b
                for idx,edges in enumerate((equal,stage)):
                    acc[h,idx]+=table(age,pattern,y,bank,q[h],edges)
        rotations.append(np.log(acc[:,:,1,:])-np.log(acc[:,:,0,:]))
    return np.stack(rotations,axis=1)


def rules(raw,parent,conf):
    logs=raw*np.where(parent,-1.,1.)[:,None,None,None]
    equal,stage=logs.mean(1).transpose(1,0,2)
    e0,e1=equal.T;s0,s1=stage.T
    delta=s1-s0
    return dict(joint=s1>0,both_confirm=(s1>0)&(e1>0),dependence_cross=(s1>0)&(s0<=0),
        above_equal=(s1>0)&(s0<=0)&(e1<=0),specific_increment=(s1>0)&(delta>conf)&(delta>e1-e0),
        repeated=(logs[:,:,1,1]>0).all(1)&(delta>conf)&(delta>e1-e0))


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same=data();n=len(y)
    age=f.Age.fillna(-1).to_numpy(int)
    fee=f[FEES].gt(0).to_numpy()
    pattern=fee[:,[0,3,4]].any(1).astype(int)+2*fee[:,[1,2]].any(1).astype(int)
    traits=np.c_[pattern>0,solo,f.CryoSleep.eq(True).fillna(False),f.VIP.eq(True).fillna(False),f.HomePlanet.eq('Europa').fillna(False)].astype(float)
    cat=pd.get_dummies(f[['HomePlanet','CryoSleep','Destination','VIP']].astype('string').fillna('?'),dtype=float).to_numpy()
    _,_,berth,party=matrices(f)
    x=np.c_[cat,berth,party,f[FEES].isna()]
    groups=f.PassengerId.str[:4].to_numpy()
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);blind=z['blind']
    OUT.mkdir(exist_ok=True);report={}
    for tag,fold in folds.items():
        raw=np.zeros((len(ids),2,2,2))
        for k in range(9):
            t=np.flatnonzero(fold!=k);q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(ids))
            path=OUT/(f'{tag}_{k}.npz' if k<8 else 'test.npz')
            if not path.exists():
                np.savez_compressed(path,t=t,ids=ids[q],labels=y[t],scores=fit(x,age,traits,pattern,y,groups,t,q))
            with np.load(path) as z:
                for key,v in [('t',t),('ids',ids[q]),('labels',y[t])]:np.testing.assert_array_equal(z[key],v)
                raw[q]=z['scores']
        p=base[tag];rows={}
        for key,decision in rules(raw,p,conf).items():
            flag=decision&(age>=0)&same[tag]
            row={s:count(flag[:n],m,p[:n]!=y) for s,m in dict(all=masks[tag]['all'],six_unreached=blind[:n],
                fresh=masks[tag]['new_orders'],child=masks[tag]['all']&(age[:n]>=0)&(age[:n]<13),
                adolescent=masks[tag]['all']&(age[:n]>=13)&(age[:n]<18)).items()}
            row.update(test=int(flag[n:].sum()),blind_test=int((flag&blind)[n:].sum()))
            rows[key]=row
        print(tag,[(k,v['all'],v['six_unreached'],v['test']) for k,v in rows.items()],flush=True)
        report[tag]=rows
    report['method']='Given other registration and party fields, estimate joint age-band and service-type pattern distributions separately for the two outcomes, averaging local probabilities in honest forests. Controls use independent conditional marginals and equally populated rather than count/profile-informed age bands. Age segments and forest leaves are learned on separate orders from local class tables. Test orders and validation bookings never provide outcome labels.'
    (ROOT/'reports/nov23_matched_learning_curve/spending_eligibility_by_life_stage_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
