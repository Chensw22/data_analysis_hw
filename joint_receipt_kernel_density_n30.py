"""Estimate the joint density of the observed receipt using complete passenger examples as mixture components."""
import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from paired_view_interactions_n28 import matrices
from remaining_shared_misses_after_panels_n29 import repeated_objections
from tied_cabin_age_releases_n29 import data


def densities(query,reference):
    # Same component for every service gives a joint density. Independent draws
    # from the same donors for each field give an otherwise identical control.
    out=[]
    for batch in np.array_split(query,max(1,int(np.ceil(len(query)/64)))):
        q=batch[:,None,:]
        r=reference[None,:,:]
        dp=(q-r)/.7
        kernel=np.where(q>0,np.where(r>0,np.exp(-.5*dp*dp),.012),
                        np.where(r>0,.012,1.))
        kernel=np.where(np.isnan(q),1.,kernel)
        ind=kernel.mean(1).prod(1)
        joint=kernel.prod(2).mean(1)
        # A finite reference population only weakly supports high-dimensional
        # joint cells. Back off to the factorized distribution with 12 pseudo-donors.
        joint=(len(reference)*joint+12*ind)/(12+len(reference))
        out.append(np.c_[ind,joint])
    return np.vstack(out)


def fit(x,fees,y,groups,t,q):
    reps=[]
    complete=np.isfinite(fees).all(1)
    response=np.c_[fees[:len(y)]>0,np.nan_to_num(fees[:len(y)])/6,y]
    for a,c in GroupKFold(2,shuffle=True,random_state=30171).split(t,groups=groups[t]):
        grow=t[a];pool=t[c][complete[t[c]]]
        assert not np.isin(groups[grow],groups[np.r_[pool,q]]).any() and not np.isin(groups[q],groups[pool]).any()
        forest=ExtraTreesRegressor(n_estimators=12,max_depth=5,min_samples_leaf=60,max_features=.8,
                                   random_state=30113,n_jobs=2)
        forest.fit(x[grow],response[grow])
        donor=forest.apply(x[pool]); query=forest.apply(x[q])
        weighted=np.zeros((len(q),2,2))
        for j in range(query.shape[1]):
            for leaf in np.unique(query[:,j]):
                idx=np.flatnonzero(query[:,j]==leaf)
                bank=pool[donor[:,j]==leaf]
                for label in (False,True):
                    sub=bank[y[bank]==label]
                    prior=(len(sub)+.5)/(len(bank)+1)
                    if len(sub)<8:
                        sub=pool[y[pool]==label]
                    weighted[idx,int(label)] += prior*densities(fees[q[idx]],fees[sub])
        log_odds=np.log(weighted[:,1].clip(1e-20))-np.log(weighted[:,0].clip(1e-20))
        reps.append(log_odds)
    return np.stack(reps,axis=1)


def rules(scores,b,conf):
    sign=np.where(b,-1.,1.)[:,None]
    independent=scores[:,:,0]*sign
    joint=scores[:,:,1]*sign
    movement=joint-independent
    return dict(joint=joint.mean(1)>0,independent=independent.mean(1)>0,
                new=(joint.mean(1)>0)&(independent.mean(1)<=0),
                replicated_new=(joint>0).all(1)&(independent<=0).all(1),
                replicated_increment=(joint>0).all(1)&(movement>conf[:,None]).all(1))


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same=data()
    n=len(y)
    groups=f.PassengerId.str[:4].to_numpy()
    reg,_,berth,party=matrices(f)
    x=np.c_[reg,berth,party]
    fees=np.log1p(f[FEES].to_numpy())
    zero=~(fees>0).any(1)
    top=np.nan_to_num(fees).argmax(1)
    core,votes=repeated_objections(f,y,ids,folds,conf,base,masks,solo,same)
    quiet=core&~votes.any(1)
    dest=ART/'nov30_joint_receipt_kernel_density'
    dest.mkdir(exist_ok=True)
    report=dict(method='Model the five bill values jointly with mixtures of complete receipts in honest local forests. Compare taking all five amounts from one donor to independent service-by-service donor draws, using the same weights and supports. Marginalize missing query services. Two disjoint structure/estimation rotations per outer holdout. Scores are joint-kernel likelihood approximations.',splits={})
    for tag,fold in folds.items():
        scores=np.empty((len(ids),2,2))
        for k in range(9):
            t=np.flatnonzero(fold!=k);q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(ids))
            path=dest/(f'{tag}_{k}.npz' if k<8 else 'test.npz')
            if not path.exists():
                vals=fit(x,fees,y,groups,t,q)
                np.savez_compressed(path,ids=ids[q],t=t,labels=y[t],scores=vals)
            with np.load(path) as z:
                for key,val in [('ids',ids[q]),('t',t),('labels',y[t])]:
                    np.testing.assert_array_equal(z[key],val)
                scores[q]=z['scores']
        assert np.isfinite(scores).all()
        b=base[tag];rows={}
        for name,change in rules(scores,b,conf).items():
            rows[name]={}
            for key,domain in dict(all=np.ones(len(f),bool),zero=zero,personal=~zero&np.isin(top,[0,3,4]),other=~zero&np.isin(top,[1,2])).items():
                flag=change&same[tag]&domain
                row={s:count(flag[:n],m,b[:n]!=y) for s,m in dict(masks[tag],persistent=quiet).items()}
                row['test']=int(flag[n:].sum())
                rows[name][key]=row
        report['splits'][tag]=rows
        print(tag,[(k,v['all']['all'],v['all']['persistent'],v['all']['test']) for k,v in rows.items()],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/joint_receipt_kernel_density_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
