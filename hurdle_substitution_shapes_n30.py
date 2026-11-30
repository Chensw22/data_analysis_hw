"""Estimate class-conditional service substitution at a fixed total with a hurdle and a beta mixture."""
import json
from time import monotonic

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import betaln, logsumexp, softmax
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from four_tied_releases_n30 import data
from paired_view_interactions_n28 import matrices
from parity_receipt_conditioning_n30 import OUT as SPLITS

OUT = ART/'nov30_hurdle_substitution_shapes'
REPORT = ROOT/'reports/nov23_matched_learning_curve/hurdle_substitution_shapes_n30.json'
A = np.arange(1, 10)
B = A[::-1].copy()
MEANS = A / (A+B)


def beta_density(a, b, logu, logv):
    return (a-1)*logu + (b-1)*logv - betaln(a,b)


def basis(share):
    # The monotone map resolves tails that are crowded near zero/one in dollar
    # share space. Its Jacobian cancels identically in all log likelihood ratios.
    u = .5 + np.arctan(np.log(share/(1-share))/3)/np.pi
    lu, lv = np.log(u), np.log1p(-u)
    return beta_density(A, B, lu[:,None], lv[:,None]), lu, lv


def class_design(x, y):
    return np.c_[x, (2*np.asarray(y,dtype=float)-1)[:,None]*x]


def shape_model(x, share, outcome, t, q):
    pred = np.empty((len(q),2,2))
    u, lu, lv = basis(share[t])
    qt, qlu, qlv = basis(share[q])
    xt = class_design(x[t], outcome[t])
    # Half the linear predictors are shared, the remainder describe class differences.
    # A stronger prior on class interactions pools information across both populations.
    penalty = np.r_[np.repeat(7., x.shape[1]),np.repeat(18., x.shape[1])][:,None]
    penalty[0] = .5
    def loss(flat):
        coefficient=flat.reshape(xt.shape[1], len(A))
        eta=xt@coefficient
        weights=softmax(eta, axis=1)
        responsibilities=softmax(eta+u, axis=1)
        log_lik=logsumexp(eta+u,axis=1)-logsumexp(eta,axis=1)
        regular=penalty*coefficient
        return -log_lik.sum()+.5*np.sum(regular*coefficient), (xt.T@(weights-responsibilities)+regular).ravel()
    sol=minimize(loss,np.zeros(xt.shape[1]*len(A)),jac=True,method='L-BFGS-B',
                 options=dict(maxiter=180,ftol=1e-8))
    if not sol.success:
        raise RuntimeError(sol.message)
    coef=sol.x.reshape(xt.shape[1],len(A))
    weights=softmax(xt@coef,axis=1)
    mu=weights@MEANS
    # Calibrate one pooled concentration on training rows only. The ablation
    # retains exactly the same conditional mean as the flexible density.
    concentration=minimize_scalar(lambda c:-beta_density(c*mu,c*(1-mu),lu,lv).sum(),
                                  bounds=(.25,80.),method='bounded')
    assert concentration.success
    for h in (0,1):
        w=softmax(class_design(x[q],np.full(len(q),h))@coef,axis=1)
        m=w@MEANS
        pred[:,h,0]=beta_density(m*concentration.x,(1-m)*concentration.x,qlu,qlv)
        pred[:,h,1]=logsumexp(np.log(w)+qt,axis=1)
    assert np.isfinite(pred).all()
    return pred


def features(f):
    fee=f[FEES].to_numpy()
    retail=np.nansum(fee[:,[1,2]],axis=1)
    personal=np.nansum(fee[:,[0,3,4]],axis=1)
    total=retail+personal
    share=np.divide(retail,total,out=np.zeros_like(total),where=total>0)
    state=np.where(retail==0,0,np.where(personal==0,2,1))
    mixed=(retail>0)&(personal>0)
    reg,bills,berth,party=matrices(f)
    log_total=np.log1p(total)
    u=(log_total-7)/1.5
    age=f.Age.fillna(28).to_numpy()
    num=(fee>0).sum(1)
    missing=np.isnan(fee).sum(1)
    # No own service name or family-share observation enters the prior or shape context.
    context=np.c_[reg,berth,party,log_total,num,missing]
    shape=np.c_[np.ones(len(f)),u,np.maximum(0,u),np.maximum(0,u-1),
                 np.clip((age-28)/25,-2,2),age<13,f.Age.isna(),f.CryoSleep.eq(True),
                 f.VIP.eq(True),num-2,missing,party[:,:2],f.Cabin.str[0].isin(['A','B','C','D'])]
    return context,np.c_[context,bills],shape,share,state,total>0,mixed


def fit(context,full,x,share,state,paid,mixed,origin,y,g,t,q):
    assert not np.isin(g[t],g[q]).any()
    a=t[paid[t]];h=q[paid[q]]
    direct=tree().fit(np.c_[context[a],share[a]],y[a]).predict(np.c_[context[h],share[h]],raw_score=True)
    full_d=tree().fit(full[a],y[a]).predict(full[h],raw_score=True)
    prior=tree().fit(context[a],y[a]).predict(context[h],raw_score=True)
    hurdle=tree().set_params(n_estimators=105).fit(np.c_[context[a],y[a]],state[a])
    np.testing.assert_array_equal(hurdle.classes_,np.arange(3))
    emission=np.column_stack([hurdle.predict_proba(np.c_[context[h],np.full(len(h),side)])[np.arange(len(h)),state[h]]
                              for side in (0,1)])
    after_hurdle=prior+np.diff(np.log(emission.clip(1e-5)),axis=1)[:,0]
    mm=mixed[h];bank=t[mixed[t]];dest=h[mm]
    within=shape_model(x,share,y,bank,dest)
    across=np.full_like(within,np.nan)
    for p in np.unique(origin[dest]):
        mask=origin[dest]==p
        across[mask]=shape_model(x,share,y,bank[origin[bank]!=p],dest[mask])
    assert np.isfinite(across).all()
    all_shape=np.stack([within,across],axis=1)
    # Arrays carry class-zero and class-one densities for each hypothesis, so
    # downstream diagnostics can score true outcomes without refitting.
    uplift=all_shape[:,:,1,:]-all_shape[:,:,0,:]
    alt=np.broadcast_to(after_hurdle[:,None],(len(h),4)).copy()
    alt[mm]+=uplift.reshape(len(dest),4)
    return h,dest,np.column_stack([direct,full_d,prior,after_hurdle,alt]),all_shape


def rules(scores,b,conf,active,mixed):
    d,raw,prior,mass,location,shape,location_other,shape_other=(scores*np.where(b,-1.,1.)[:,None]).T
    dual=(shape>0)&(shape_other>0)
    return {k:active&flag for k,flag in dict(
        direct=d>0,raw=raw>0,mass=mass>0,location=location>0,shape=shape>0,other=shape_other>0,
        both=dual,shape_crossing=dual&mixed&(location<=0)&(location_other<=0),
        beyond_direct=dual&mixed&(d<=0)&(raw<=0),
        class_evidence=dual&mixed&(shape-mass>conf)&(shape_other-mass>conf),
        shape_only=dual&mixed&(shape-location>conf)&(shape_other-location_other>conf),
        shape_and_raw=dual&mixed&(raw>0)&(shape>location)&(shape_other>location_other),
    ).items()}


def run():
    started=monotonic()
    f,y,_,ids,_,conf,base,masks,_,same=data();n=len(y)
    idx=pd.Index(ids);g=f.PassengerId.str[:4].to_numpy();origin=f.HomePlanet.fillna('?').to_numpy(str)
    context,full,x,r,state,paid,mixed=features(f)
    b=base['random'];wrong=y!=b[:n]
    active=paid&same['random']&same['ordered']&(b==base['ordered'])
    with np.load(ART/'nov30_remaining_error_sources/aligned.npz') as archived:
        for key,v in [('ids',ids),('y',y)]:np.testing.assert_array_equal(archived[key],v)
        old=archived['old'];scope=archived['still_unrecovered']
    mixed_zone=scope&mixed&~b
    assert (scope[:n]&wrong).sum()==435 and (mixed_zone[:n]&wrong).sum()==167
    populations=dict(all=np.ones(len(ids),bool),scope435=scope,previous483=old,mixed167=mixed_zone,
                     Earth167=mixed_zone&(origin=='Earth'),Mars167=mixed_zone&(origin=='Mars'),
                     from_transport=b,to_transport=~b)
    def stats(flag):
        return {k:dict(**count(flag[:n],z[:n]&masks['random']['all'],wrong),test=int((flag[n:]&z[n:]).sum()))
                for k,z in populations.items()}|{'later':count(flag[:n],masks['random']['new_orders'],wrong)}
    inventory={k:dict(train=int(z[:n].sum()),errors=int((z[:n]&wrong).sum()),test=int(z[n:].sum()))
               for k,z in populations.items() if k in ('scope435','mixed167','Earth167','Mars167')}
    OUT.mkdir(exist_ok=True)
    all_votes={};report={};diagnostics={}
    for tag in ('random','ordered','extra'):
        raw=np.zeros((len(ids),8));shape=np.full((len(ids),2,2,2),np.nan)
        for k in range(8):
            with np.load(SPLITS/f'{tag}_{k}.npz') as s:
                t=s['t'];q=idx.get_indexer(s['ids']);np.testing.assert_array_equal(s['labels'],y[t])
            assert (q>=0).all() and not np.isin(g[t],g[q]).any()
            h=q[paid[q]];dest=q[mixed[q]]
            path=OUT/f'{tag}_{k}.npz'
            if not path.exists():
                p,mm,v,ss=fit(context,full,x,r,state,paid,mixed,origin,y,g,t,q)
                np.testing.assert_array_equal(h,p);np.testing.assert_array_equal(dest,mm)
                np.savez_compressed(path,t=t,labels=y[t],ids=ids[h],mixed_ids=ids[dest],scores=v,shape=ss)
            with np.load(path) as s:
                for key,val in [('t',t),('labels',y[t]),('ids',ids[h]),('mixed_ids',ids[dest])]:
                    np.testing.assert_array_equal(s[key],val)
                raw[h]=s['scores'];assert np.isnan(shape[dest]).all();shape[dest]=s['shape']
        assert np.isfinite(shape[mixed]).all()
        all_votes[tag]=rules(raw,b,conf,active,mixed)
        report[tag]={name:stats(v) for name,v in all_votes[tag].items()}
        diag={}
        for key,z in dict(mixed=mixed[:n],Earth=mixed[:n]&(origin[:n]=='Earth'),
                          Mars=mixed[:n]&(origin[:n]=='Mars'),mixed167=mixed_zone[:n]).items():
            i=np.flatnonzero(z); truth=shape[i,:,y[i].astype(int),:]
            # Numpy's paired advanced indexes have (passenger, catalogue, ablation) order.
            assert truth.shape==(len(i),2,2)
            diag[key]=dict(mean_shape_minus_same_mean=(truth[:,:,1]-truth[:,:,0]).mean(0).tolist(),
                           transport_accuracy=((raw[i]>0)==y[i,None]).mean(0).tolist())
        diagnostics[tag]=diag
        print(tag,report[tag]['shape_only']['mixed167'],flush=True)
    repeated={}
    for k in all_votes['random']:
        ballot=np.stack([v[k] for v in all_votes.values()]).sum(0)
        for m in (2,3):repeated[f'{m}_{k}']=ballot>=m
    report['replicated']={k:stats(v) for k,v in repeated.items()}
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,**repeated)
    REPORT.write_text(json.dumps(dict(inventory=inventory,diagnostics=diagnostics,results=report,method=
        'Use a three-way hurdle for retail-only, personal-only, and mixed spending given the recorded total '
        'and context, followed by a normalized mixture of nine Bernstein beta densities on transformed retail '
        'share. Outcomes and budget/demographic predictors change the mixture weights. The location control '
        'is one beta with exactly the same predicted conditional mean, its scalar precision selected on training '
        'rows. Independently re-estimate the mixture on other origins alone for each query population, while '
        'leaving the common prior and hurdle fixed. All amount models use positive recorded spend; incomplete '
        'receipts use recorded-family subtotals and declare missing-count covariates. The raw comparator uses '
        'all five recorded values. A correction must be supported by at least two of three booking-held fits. '
        'Score columns: direct share, raw, prior, hurdle, pooled location, pooled shape, other-origin location, '
        'other-origin shape. Diagnostic density scores compare pooled then other-origin fits.',elapsed_seconds=monotonic()-started),
        indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
