"""Model service substitutions given the number of purchases in each receipt family."""
import json
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from audit_remaining_mixed_receipt_votes_n30 import populations
from four_tied_releases_n30 import data
from joint_split_search_n30 import OUT as SEARCH
from paired_view_interactions_n28 import matrices

OUT=ART/'nov30_service_subset_substitution'
REPORT=ROOT/'reports/nov23_matched_learning_curve/service_subset_substitution_n30.json'
STATES=np.array(list(product([0.,1.],repeat=5)))
RETAIL=[1,2]
PERSONAL=[0,3,4]
LOW=np.tril_indices(5,-1)


def design(frame):
    values=frame[FEES].to_numpy()
    used=values>0
    missing=~np.isfinite(values)
    raw=np.nan_to_num(values)
    match_families=np.ones((len(raw),len(STATES)),bool)
    for cols in (RETAIL,PERSONAL):
        match_families &= used[:,cols].sum(1)[:,None]==STATES[:,cols].sum(1)
    allowed=match_families & ~((missing.astype(float)@STATES.T)>0)
    key=used@(2**np.arange(4,-1,-1))
    np.testing.assert_array_equal(STATES[key],used)
    assert allowed[np.arange(len(key)),key].all()
    reg,_,berth,party=matrices(frame)
    sorted_fees=np.column_stack([np.sort(np.log1p(raw[:,cols]),axis=1) for cols in (RETAIL,PERSONAL)])
    sizes=np.column_stack([used[:,cols].sum(1) for cols in (RETAIL,PERSONAL)])
    context=np.c_[reg,berth,party,sorted_fees,missing,sizes]
    x=np.c_[np.ones(len(raw)), reg,sorted_fees/7, sizes/3, np.log1p(raw.sum(1))/7]
    return context,x,key,allowed,(sizes>0).all(1)


def volume(pars):
    factor=np.eye(5)
    factor[LOW]=pars
    cov=factor@factor.T+.25*np.eye(5)
    logs=np.zeros(32)
    deriv=np.zeros((32,len(pars)))
    for i,state in enumerate(STATES):
        where=np.flatnonzero(state)
        if not len(where):continue
        loc=np.ix_(where,where)
        minor=cov[loc]
        sign,logs[i]=np.linalg.slogdet(minor)
        assert sign>0
        grad=np.zeros((5,5))
        grad[loc]=np.linalg.inv(minor)
        deriv[i]=2*(grad@factor)[LOW]
    return logs,deriv


def estimate(x,key,allowed,t,q,mode):
    xt=x[t];choices=allowed[t];observed=key[t]
    pairs=(STATES[:,LOW[0]]*STATES[:,LOW[1]])
    width=xt.shape[1]*5
    def params(w):
        if mode=='additive':return np.zeros(32),None
        if mode=='pairwise':return pairs@w[width:],pairs
        return volume(w[width:])
    def loss(w):
        logvolume,dv=params(w)
        score=(xt@w[:width].reshape(-1,5))@STATES.T+logvolume
        score=np.where(choices,score,-np.inf)
        obj=(logsumexp(score,axis=1)-score[np.arange(len(t)),observed]).sum()+2*(w@w)
        err=softmax(score,axis=1)
        err[np.arange(len(t)),observed]-=1.
        grad=(xt.T@(err@STATES)).ravel()
        if dv is not None:grad=np.r_[grad,err.sum(0)@dv]
        return obj,grad+4*w
    start=np.zeros(width if mode=='additive' else width+10)
    if mode=='volume':
        start[width:]=np.random.default_rng(39439).normal(0,.35,10)
    opt=minimize(loss,start,jac=True,method='L-BFGS-B',options=dict(maxiter=350,ftol=2e-8))
    if not opt.success:raise RuntimeError(opt.message)
    lr,_=params(opt.x)
    sq=(x[q]@opt.x[:width].reshape(-1,5))@STATES.T+lr
    norm=logsumexp(np.where(allowed[q],sq,-np.inf),axis=1)
    return sq[np.arange(len(q)),key[q]]-norm


def fit(context,x,key,allowed,y,g,t,q):
    assert not np.isin(g[t],g[q]).any()
    prior=tree().fit(context[t],y[t]).predict(context[q],raw_score=True)
    xx=x.copy()
    xx[:,1:]=((xx[:,1:]-xx[t,1:].mean(0))/xx[t,1:].std(0).clip(.18)).clip(-5,5)
    scores=[]
    for mode in ('additive','pairwise','volume'):
        a,b=[estimate(xx,key,allowed,t[y[t]==label],q,mode) for label in [False,True]]
        scores.append(prior+b-a)
    return np.column_stack([prior,*scores])


def run():
    f,y,_,ids,folds,conf,base,masks,solo,same=data()
    n=len(y);g=f.PassengerId.str[:4].to_numpy()
    context,x,key,allowed,mixed=design(f)
    scope,repeated=populations(f,y,ids,folds,conf,base,solo,same)
    untouched=scope&~repeated.any(1)
    assert (untouched&y).sum()==178
    OUT.mkdir(exist_ok=True);idx=pd.Index(ids);flags={};metrics={}
    for tag,fold in folds.items():
        raw=np.full((len(f),4),np.nan)
        for k in range(8):
            train=np.flatnonzero(mixed[:n]&(fold!=k))
            with np.load(SEARCH/f'{tag}_{k}.npz') as archive:
                q=idx.get_indexer(archive['ids'])
                assert (q>=0).all()
                np.testing.assert_array_equal(q[q<n],np.flatnonzero(fold==k))
            q=q[mixed[q]]
            path=OUT/f'{tag}_{k}.npz'
            if not path.exists():
                values=fit(context,x,key,allowed,y,g,train,q)
                np.savez_compressed(path,t=train,y=y[train],ids=ids[q],scores=values)
            with np.load(path) as z:
                for k1,v in [('t',train),('y',y[train]),('ids',ids[q])]:np.testing.assert_array_equal(z[k1],v)
                raw[q]=z['scores']
        assert np.isfinite(raw[mixed]).all()
        prior,additive,pair,volume=raw.T
        eligible=mixed&same[tag]&~base[tag]
        direct=volume>0
        rules=dict(direct_volume=direct,direct_pair=pair>0,both_interactions=direct&(pair>0),
                   incremental=direct&(additive<=0)&(prior<=0),both_incremental=direct&(pair>0)&(additive<=0),
                   exceeds_margin=direct&(volume-additive>conf),conditional_control=additive>0)
        flags[tag]={name:decision&eligible for name,decision in rules.items()}
        bank=masks[tag]['all']&mixed[:n]
        metrics[tag]=dict(accuracy=((raw[:n][bank]>=0)==y[bank,None]).mean(0).tolist(),
                          loss=(np.logaddexp(0,raw[:n][bank])-y[bank,None]*raw[:n][bank]).mean(0).tolist())
    flags['repeat']={k:val&flags['ordered'][k] for k,val in flags['random'].items()}
    for tag,choices in flags.items():
        ref='random' if tag=='repeat' else tag
        metrics.setdefault(tag,{})['rules']={k:dict(all=count(flag[:n],masks[ref]['all'],~(base[ref][:n]==y)),
            fresh=count(flag[:n],masks[ref]['new_orders'],y),scope199=count(flag[:n],scope,y),
            scope178=count(flag[:n],untouched,y),test=int(flag[n:].sum())) for k,flag in choices.items()}
        print(tag,metrics[tag],flush=True)
    metrics['method']=('Condition on the number of present positive items separately in retail and personal services, '
                       'on which fields are observable and on amounts sorted within each family. For each outcome estimate '
                       'the probability of the observed set relative to all feasible sets of equal family counts. '
                       'Compare additive item preferences with unconstrained pairwise terms or a positive definite '
                       'determinantal set likelihood for substitution between services. All three alternatives use identical '
                       'designs, an identity-blind outcome prior and two genuine booking-held allocations. Only mixed '
                       'receipts with four scored releases saying not transported are eligible. Unknown fields are omitted '
                       'from available choices. Counts in the 178/199 populations refer only to training examples.')
    REPORT.write_text(json.dumps(metrics,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
