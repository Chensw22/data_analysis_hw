"""Update the release's booking-total distribution from observed spending organisation."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from compare_companion_bill_rankings_d01 import TAGS
from scored_missing_receipts_d01 import load

OUT=ART/'dec01_calibrate_booking_count_dispersion'
REPORT=ROOT/'reports/nov23_matched_learning_curve/calibrate_booking_count_dispersion_d01.json'
MODES=('intercept_and_size','with_receipts','with_receipt_dispersion')


def components(bookings,base,conf,fees,frame):
    width=max(map(len,bookings))+1
    logmass=np.full((len(bookings),width),-np.inf)
    means=np.empty(len(bookings))
    size=np.array(list(map(len,bookings)))
    state_tables=[]
    design=[]
    sign=np.where(base,1.,-1.)
    native=(sign*conf).clip(-8,8)
    # The conditional allocation table is fixed for each total. Only the
    # probability assigned to each total can change during calibration.
    for i,rows in enumerate(bookings):
        states=(np.arange(1<<len(rows))[:,None]>>np.arange(len(rows)))&1
        totals=states.sum(1)
        logjoint=states@native[rows]-np.logaddexp(0,native[rows]).sum()
        joint=np.exp(logjoint)
        masses=np.bincount(totals,weights=joint,minlength=len(rows)+1)
        logmass[i,:len(masses)]=np.log(masses)
        weights=np.zeros((len(masses),len(rows)))
        np.add.at(weights,totals,joint[:,None]*states)
        state_tables.append(weights/masses[:,None])
        means[i]=totals@joint
        amounts=fees[rows]
        spent=amounts>0
        group_bill=np.log1p(amounts.sum(0))
        any_spend=spent.any(1)
        fractions=amounts.sum(1)/max(1,amounts.sum())
        mixed=spent[:,[1,2]].any(1)&spent[:,[0,3,4]].any(1)
        design.append(np.r_[np.log1p(len(rows)),base[rows].mean(),conf[rows].mean(),group_bill,
                            spent.mean(0), any_spend.mean(),mixed.mean(),np.square(fractions).sum(),
                            frame.Age.iloc[rows].lt(13).mean(),frame.CryoSleep.iloc[rows].eq(True).mean()])
    np.testing.assert_allclose(logsumexp(logmass,axis=1),0,atol=1.e-9)
    offset=(np.arange(width)-means[:,None])/np.sqrt(size[:,None])
    return logmass,np.stack([offset,offset**2],axis=2),state_tables,np.vstack(design)


def estimate(z,mass,basis,target,train,query,modes):
    centered=((z-z[train].mean(0))/z[train].std(0).clip(.15)).clip(-5,5)
    mapped=np.c_[np.ones(len(z)),centered]
    x=mapped[train]
    features=basis[train,:,:modes]
    mass_t=mass[train]
    observed=features[np.arange(len(train)),target[train]]
    penalty=np.full((mapped.shape[1],modes),8.)
    penalty[0]=2.
    def loss(flat):
        coef=flat.reshape(penalty.shape)
        value=mass_t+np.einsum('ij,ikj->ik',x@coef,features)
        normalized=logsumexp(value,axis=1)
        p=np.exp(value-normalized[:,None])
        difference=np.einsum('ik,ikj->ij',p,features)-observed
        value_loss=(normalized-value[np.arange(len(train)),target[train]]).sum()
        return value_loss+np.sum(penalty*coef**2),(x.T@difference+2*penalty*coef).ravel()
    fit=minimize(loss,np.zeros(penalty.size),jac=True,method='L-BFGS-B',
                 options={'maxiter':240,'ftol':1.e-10})
    if not fit.success:
        raise RuntimeError(fit.message)
    query_basis=basis[query,:,:modes]
    return softmax(mass[query]+np.einsum('ij,ikj->ik',mapped[query]@fit.x.reshape(penalty.shape),query_basis),axis=1)


def run():
    ids,y,base,known,later,common,quiet,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    g=frame.PassengerId.str[:4].astype(int).to_numpy()
    members=[v for v in frame.groupby(g).indices.values() if len(v)>1]
    population=np.concatenate(members)
    first=np.array([rows[0] for rows in members])
    trainable=np.array([r[-1]<n and known[r].all() and not later[r].any() for r in members])
    target=np.array([y[r].sum() if r[-1]<n else -1 for r in members])
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as archive:
        np.testing.assert_array_equal(ids,archive['ids'])
        conf=archive['conf']
    fees=frame[FEES].fillna(0).to_numpy()
    mass,axes,tables,z=components(members,base,conf,fees,frame)
    wrong=y!=base[:n]
    areas=dict(all=known,common=known&common[:n],persistent=known&quiet[:n],late=later)
    def stats(mask):
        return {name:count(mask[:n],m,wrong) for name,m in areas.items()}|{'test':int(mask[n:].sum())}
    results={}
    masks=[]
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        grouped=allocation(g,tag,4) if tag!='contiguous' else 4*g//(g.max()+1)
        fold=grouped[first]
        scores=np.full((len(ids),len(MODES)),np.nan)
        native_loss=[]
        updated_loss=[]
        for k in range(4):
            t=np.flatnonzero(trainable&(fold!=k))
            q=np.flatnonzero(fold==k)
            assert np.intersect1d(g[first[t]],g[first[q]]).size==0
            judged=target[q]>=0
            native_loss.extend((-mass[q[judged],target[q[judged]]]).tolist())
            review=[]
            for i,(design,width) in enumerate(((z[:,:3],1),(z,1),(z,2))):
                p=estimate(design,mass,axes,target,t,q,width)
                losses=-np.log(p[judged,target[q[judged]]].clip(1.e-12))
                review.append(losses)
                for j,order in enumerate(q):
                    total=len(tables[order])
                    scores[members[order],i]=p[j,:total]@tables[order]
            updated_loss.extend(np.stack(review,axis=1).tolist())
        assert np.isfinite(scores[population]).all()
        available=np.isfinite(scores[:,0])
        simple,new,flex=((scores>=.5)!=base[:,None]).T
        policy=dict(count_receipts=available&new, variation=available&flex,
                    extra_from_bills=available&new&~simple,
                    extra_from_dispersion=available&flex&~simple&~new)
        masks.append(policy)
        results[tag]=dict(count_log_loss=[float(np.mean(native_loss)),*np.mean(updated_loss,axis=0).tolist()],
                          actions={key:stats(flag) for key,flag in policy.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=scores,**policy)
    results['repeated']={key:stats(np.stack([r[key] for r in masks]).sum(0)>=2) for key in masks[0]}
    REPORT.write_text(json.dumps(dict(reference=59199611,modes=MODES,results=results,method=
        'Enumerate the independent count law from archived confidence and release decisions. Hold the '
        'distribution of members conditional on count fixed. Fit count-specific likelihood tilts in '
        'the mean alone or also the dispersion, using size and financial organisation in other early '
        'fully scored orders. No focal, test or reserved late outcomes enter fitting. The archived '
        'confidence is a proxy for release probabilities and used previously inspected local data.'),
        indent=2)+'\n')
    print(results['repeated'])


if __name__=='__main__':
    with threadpool_limits(1):
        run()
