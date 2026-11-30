"""Test whether within-planet and sleep-state mixed membership is identifiable and improves outcomes."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp, roots_jacobi
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count,tree
from audit_remaining_error_sources_n30 import OUT as SOURCES
from four_tied_releases_n30 import data
from paired_view_interactions_n28 import matrices
from route_consensus_age_receipt_n30 import membership

OUT=ART/'nov30_identify_mixed_passenger_membership'
REPORT=ROOT/'reports/nov23_matched_learning_curve/identify_mixed_passenger_membership_n30.json'
MODES=['baseline','one_type','posterior_mean','mixed_membership','registration_only']


def data_fields(f):
    def code(s):return pd.factorize(s.astype('string').fillna('?'),sort=True)[0]
    group=f.PassengerId.str[:4]
    cabin=f.Cabin.str.split('/',expand=True)
    context=code(f.HomePlanet.astype('string').fillna('?')+'/'+f.CryoSleep.astype('string').fillna('?'))
    age=np.digitize(f.Age.fillna(-1),[0,6,13,18,25,36,50,65])
    size=group.map(group.value_counts()).to_numpy().clip(1,5)-1
    charge=f[FEES].to_numpy()
    fee=np.where(np.isnan(charge),0,1+np.digitize(charge,[1,150,700,1800]))
    fields=np.column_stack([age,code(f.Destination),code(f.VIP),code(cabin[0]),code(cabin[2]),size,fee])
    return context,fields,6


def simplex(mixed):
    if not mixed:return np.eye(3),np.ones(3)/3
    alpha=.45
    def beta_grid(a,b):
        x,w=roots_jacobi(7,b-1,a-1)
        return (x+1)/2,w/w.sum()
    u,wu=beta_grid(alpha,2*alpha);v,wv=beta_grid(alpha,alpha)
    a,b=np.meshgrid(u,v,indexing='ij')
    points=np.stack([a,(1-a)*b,(1-a)*(1-b)],axis=2).reshape(-1,3)
    weights=np.outer(wu,wv).ravel()
    np.testing.assert_allclose(points.sum(1),1.)
    np.testing.assert_allclose(weights@points,np.ones(3)/3,atol=1.e-12)
    return points,weights


def posterior(tables,grid,weights,c,x,keep):
    out=np.broadcast_to(np.log(weights),(len(c),len(grid))).copy()
    for j in keep:
        probabilities=tables[j]@grid.T
        out+=np.log(probabilities[c,x[:,j]])
    norm=logsumexp(out,axis=1)
    return np.exp(out-norm[:,None]),norm


def estimate(c,x,t,mixed):
    grid,prior=simplex(mixed)
    rng=np.random.default_rng(63809)
    ng=int(c.max()+1);width=x.max(0)+1
    # Same matched emission families under pure and fractional membership.
    tables=[]
    for j,s in enumerate(width):
        weights=np.bincount(x[t,j],minlength=s)+1.
        theta=weights[:,None]*np.exp(rng.normal(0,.65,size=(s,3)))
        tables.append(np.broadcast_to(theta/theta.sum(0),(ng,s,3)).copy())
    groups=[np.flatnonzero(c[t]==i) for i in range(ng)]
    local=x[t];data_c=c[t]
    for _ in range(28):
        prob,_=posterior(tables,grid,prior,data_c,local,range(x.shape[1]))
        for j,s in enumerate(width):
            expectation=np.zeros((ng,s,3))
            for i,rows in enumerate(groups):
                mass=np.zeros((s,len(grid)))
                np.add.at(mass,local[rows,j],prob[rows])
                # One latent draw per field. Its responsibility depends both on
                # the individual membership and this particular observed symbol.
                th=tables[j][i]
                expectation[i]=th*((mass/(th@grid.T))@grid)
            prior_emission=expectation.sum(0)+.5
            prior_emission/=prior_emission.sum(0)
            counts=expectation+30*prior_emission[None,:,:]
            tables[j]=counts/counts.sum(1,keepdims=True)
    return tables,grid,prior


def geometry(c,x,boundary,groups):
    split=GroupKFold(4,shuffle=True,random_state=63727)
    tr,ho=next(split.split(x,groups=groups))
    all_rows=np.arange(len(x)); whole=range(x.shape[1]);first=range(boundary)
    last=range(boundary,x.shape[1])
    posterior_arrays=[];metrics={}
    for mixed in (False,True):
        fit=estimate(c,x,tr,mixed)
        full,ll=posterior(*fit,c[ho],x[ho],whole)
        registration,reg_ll=posterior(*fit,c[ho],x[ho],first)
        receipt,fee_ll=posterior(*fit,c[ho],x[ho],last)
        prior=fit[-1]
        key='mixed' if mixed else 'single'
        def kl(p):return float(np.mean(np.sum(p*(np.log(p.clip(1e-30))-np.log(prior)),axis=1)))
        metrics[key]=dict(held_rows=len(ho),manifest_log_density=float(ll.mean()),
            receipt_given_registration=float((ll-reg_ll).mean()),registration_given_receipt=float((ll-fee_ll).mean()),
            information_registration=kl(registration),information_receipt=kl(receipt),information_all=kl(full))
        del fit
        tables,grid,prior=estimate(c,x,all_rows,mixed)
        pts=posterior(tables,grid,prior,c,x,whole)[0]
        registration=posterior(tables,grid,prior,c,x,first)[0]
        posterior_arrays.append((grid,pts,registration))
    return posterior_arrays,metrics


def calibrate(points,posterior_prob,features,offset,target,cal,q,mean_only=False):
    # Integrate a logistic outcome curve over each passenger's manifest posterior.
    # A common linear term is present even in the no-class comparator.
    d=features
    grid=points[:,:2]-1/3
    m=posterior_prob@grid
    def predict(params,rows):
        w=params.reshape(d.shape[1],3)
        coeff=d[rows]@w
        core=offset[rows]+coeff[:,0]
        if mean_only:
            p=expit(core+np.einsum('ij,ij->i',m[rows],coeff[:,1:]))
            v=p*(1-p)
            return p,np.c_[v,v[:,None]*m[rows]]
        p_states=expit(core[:,None]+coeff[:,1:]@grid.T)
        change=posterior_prob[rows]*p_states*(1-p_states)
        p=np.sum(posterior_prob[rows]*p_states,axis=1)
        return p,np.c_[change.sum(1),change@grid]
    def loss(w):
        p,dp=predict(w,cal)
        p=p.clip(1e-10,1-1e-10)
        r=(p-target)/(p*(1-p))
        score=-np.where(target,np.log(p),np.log1p(-p)).sum()+3*w@w
        gradient=(d[cal].T@(dp*r[:,None])).ravel()+6*w
        return score,gradient
    result=minimize(loss,np.zeros(d.shape[1]*3),jac=True,method='L-BFGS-B',options=dict(maxiter=260))
    if not result.success:raise RuntimeError(result.message)
    return predict(result.x,q)[0]


def fit(x,groups,des,profiles,y,t,q):
    assert not np.isin(groups[t],groups[q]).any()
    pure,mix=profiles;result=[]
    for a,b in GroupKFold(2,shuffle=True,random_state=63823).split(t,groups=groups[t]):
        grow,cal=t[a],t[b]
        log_odds=np.zeros(len(x))
        rows=np.r_[cal,q]
        log_odds[rows]=tree().set_params(n_jobs=1).fit(x[grow],y[grow]).predict(x[rows],raw_score=True)
        design=np.c_[des,log_odds.clip(-4,4)]
        common=(design,log_odds,y[cal],cal,q)
        baseline=calibrate(np.ones((1,3))/3,np.ones((len(x),1)),*common)
        single=calibrate(pure[0],pure[1],*common)
        average=calibrate(mix[0],mix[1],*common,mean_only=True)
        joint=calibrate(mix[0],mix[1],*common)
        registration=calibrate(mix[0],mix[2],*common)
        result.append(np.column_stack([baseline,single,average,joint,registration]))
    return np.mean(result,axis=0)


def rules(raw,b,confidence):
    control,single,average,joint,registration=(logit(raw.clip(.001,.999))*np.where(b,-1.,1.)[:,None]).T
    return dict(one_type=single>0,one_type_crossing=(single>0)&(control<=0),
        direct=joint>0,above_calibration=(joint>0)&(control<=0),
        new_vs_single=(joint>0)&(single<=0),above_comparators=(joint>0)&(single<=0)&(control<=0),
        agrees_across_views=(joint>0)&(registration>0)&(joint-control>confidence),
        marginalization_gain=(joint>0)&(average<=0))


def run():
    f,y,g,ids,folds,conf,base,masks,_,same=data();n=len(y)
    groups=f.PassengerId.str[:4].to_numpy()
    c,x,boundary=data_fields(f)
    b=base['random']
    agree=same['random']&same['ordered']&(b==base['ordered'])
    with np.load(SOURCES/'aligned.npz') as z:
        for key,val in [('ids',ids),('y',y)]:np.testing.assert_array_equal(z[key],val)
        remain=z['still_unrecovered']
    wrong=b[:n]!=y
    assert (remain[:n]&wrong).sum()==435 and np.sum(remain[:n]&~wrong)==4554
    amount=f[FEES].gt(0).to_numpy()
    zero=~amount.any(1)&b
    mixed=amount[:,[1,2]].any(1)&amount[:,[0,3,4]].any(1)&~b
    model_features=np.column_stack(matrices(f))
    both_services=amount[:,[1,2]].any(1)&amount[:,[0,3,4]].any(1)
    des=np.c_[np.ones(len(f)),amount.any(1),both_services,f.CryoSleep.eq(True),f.HomePlanet.eq('Earth'),f.Age.ge(13)].astype(float)
    OUT.mkdir(exist_ok=True)
    geo=OUT/'geometry.npz'
    if not geo.exists():
        profiles,info=geometry(c,x,boundary,groups)
        raw={k+'_'+str(i):v for i,p in enumerate(profiles) for k,v in zip(['grid','posterior','registration'],p,strict=True)}
        np.savez_compressed(geo,ids=ids,c=c,x=x,info=json.dumps(info),**raw)
    with np.load(geo) as z:
        for k,v in [('ids',ids),('c',c),('x',x)]:np.testing.assert_array_equal(z[k],v)
        profiles=[tuple(z[k+'_'+str(i)] for k in ['grid','posterior','registration']) for i in range(2)]
        info=json.loads(str(z['info']))
    for _,a,h in profiles:
        np.testing.assert_allclose(a.sum(1),1.)
        np.testing.assert_allclose(h.sum(1),1.)
    report={'unlabeled_structure':info};votes={};packet=dict(ids=ids,y=y,remain=remain,names=np.array(MODES))
    def tally(v):
        return {k:count(v[:n],m,wrong) for k,m in dict(all=masks['random']['all'],later=masks['random']['new_orders'],
            remain=remain[:n],zero=remain[:n]&zero[:n],mixed=remain[:n]&mixed[:n]).items()}|dict(test=int(v[n:].sum()),
            remain_test=int((v[n:]&remain[n:]).sum()))
    partitions=dict(folds)
    new=np.empty(n,int)
    for k,(_,h) in enumerate(GroupKFold(8,shuffle=True,random_state=30617).split(g,groups=g)):new[h]=k
    partitions['30617']=new
    for tag,fold in partitions.items():
        tf=membership(groups[n:],tag,g,fold)
        raw=np.full((len(f),len(MODES)),np.nan)
        for k in range(8):
            t=np.flatnonzero(fold!=k)
            q=np.r_[np.flatnonzero(fold==k),n+np.flatnonzero(tf==k)]
            path=OUT/f'{tag}_{k}.npz'
            if not path.exists():
                p=fit(model_features,groups,des,profiles,y,t,q)
                np.savez_compressed(path,t=t,ids=ids[q],labels=y[t],scores=p)
            with np.load(path) as z:
                for ky,val in [('t',t),('ids',ids[q]),('labels',y[t])]:np.testing.assert_array_equal(z[ky],val)
                raw[q]=z['scores']
        assert np.isfinite(raw).all()
        packet[tag]=raw
        votes[tag]={k:v&agree for k,v in rules(raw,b,conf).items()}
        p=raw[:n].clip(.001,.999)
        report[tag]=dict(rows={k:tally(v) for k,v in votes[tag].items()},
             outcome_log_loss=dict(zip(MODES,-np.where(y[:,None],np.log(p),np.log1p(-p)).mean(0),strict=True)))
        print(tag,report[tag],flush=True)
    report['two_of_three']={k:tally(np.sum([v[k] for v in votes.values()],axis=0)>=2) for k in votes['random']}
    report['method']=('Use three archetypes with origin/sleep-specific emission frequencies shrunk to the global archetype. '
                      'Under mixed membership every observed field may arise from a different archetype. Integrate the '
                      'shared passenger proportions with Dirichlet(.45,.45,.45) simplex quadrature and fit by EM on '
                      'unlabeled manifests. Compare a three-class model in which all fields share one class. Check held-booking '
                      'receipt likelihood conditional on registration before training unsupervised geometry on the full roster, '
                      'including test features without outcomes. Calibrate baseline outcome logits, single-class or mixed-'
                      'membership logistic effects on bookings separate from baseline fitting; swap the halves. Three real '
                      'outer training assignments for all train and test bookings. The 435-error scope is historical.')
    np.savez_compressed(OUT/'aligned.npz',**packet)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print('repeat',report['two_of_three'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
