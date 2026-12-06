"""Exact edge marginal probabilities for the already scored cross-booking assignment."""
from itertools import permutations
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax,xlogy
from sklearn.linear_model import LogisticRegression
from experiments.booking_bill_permanent_d05.law import log_partition
from experiments.booking_party_matching_d06 import pairs as previous


def coefficients(full,left,right,cells):
    # Replay the original auxiliary training, omitting only reporting on held membership labels.
    rng=np.random.default_rng(74922)
    fold={b:i%4 for i,b in enumerate(rng.permutation(np.array(sorted(full))))}
    endpoints=np.concatenate([np.c_[np.repeat(a,len(b)),np.tile(b,len(a))] for a,b in cells])
    feat=np.asarray([previous.design(full[a],full[b]) for a,b in endpoints])
    split=np.sort([[fold[a],fold[b]] for a,b in endpoints],axis=1)
    result=np.full((len(feat),2),np.nan)
    for i in range(4):
        for j in range(i,4):
            bank=[b for b in left if fold[b] not in (i,j)]
            train,_=previous.derange(bank,left,right,75209+i*4+j)
            target=np.tile([1,0],len(train)//2)
            flip=np.repeat(rng.integers(2,size=len(train)//2),2)
            mask=np.all(split==[i,j],axis=1)
            for k,y in enumerate((target,target^flip)):
                model=LogisticRegression(C=1.,max_iter=400).fit(train,y)
                result[mask,k]=model.decision_function(feat[mask])
    assert np.isfinite(result).all()
    return result


def brute(scores):
    m=scores.shape[-1]
    perms=np.array(list(permutations(range(m))))
    logmass=scores[:,np.arange(m),perms].sum(axis=2)
    return np.einsum('hp,pij->hij',softmax(logmass,axis=1),np.eye(m)[perms])


def moments(p,v):
    good=np.isfinite(v)
    den=p@good.astype(float)
    a=np.nan_to_num(v)
    mean=np.divide(p@a,den,out=np.full_like(den,np.nan),where=den>0)
    # Center the variance explicitly to prevent rounding noise for constant attributes.
    diff=np.where(good[None,:,:],v[None,:,:]-mean[:,None,:],0.)
    var=np.divide(np.einsum('ij,ijk->ik',p,diff*diff),den,out=np.full_like(den,np.nan),where=den>0)
    entropy=-xlogy(p,p).sum(1)/np.log(len(v)) if len(v)>1 else np.zeros(len(v))
    return np.c_[mean,np.sqrt(np.maximum(var,0.)),entropy,p.max(1)]


def render(full,left,right,groups,archive):
    cells=previous.candidate_cells(full)
    logits=coefficients(full,left,right,cells)
    keys=('distance','real','sham')
    lookup={k:dict(zip(archive['booking'],archive[k],strict=True)) for k in keys}
    n=max(full)+1
    matrices={k:np.full((n,22),np.nan) for k in keys}
    probs=[]; endpoints=[]
    start=0
    enum_n=0;worst=0.; residual=0.
    sizes={}
    for a,b in cells:
        m=len(a)
        sizes[m]=sizes.get(m,0)+1
        D=np.log1p(abs(a[:,None]-b))
        weight=logits[start:start+m*m].T.reshape(2,m,m)-.10*D
        score=np.concatenate([-D[None,:,:],weight])
        start+=m*m
        _,p=log_partition(score,derivative=True)
        assert np.isfinite(p).all() and np.all(p>=0) and np.all(p<=1.+1e-12)
        residual=max(residual,float(np.max(abs(p.sum(1)-1))),float(np.max(abs(p.sum(2)-1))))
        if m<=6:
            expected=brute(score)
            worst=max(worst,float(np.max(abs(p-expected))))
            np.testing.assert_allclose(p,expected,rtol=1e-11,atol=1e-12)
            enum_n+=1
        left_attrs=np.array([full[u].summary for u in a])
        right_attrs=np.array([full[v].summary for v in b])
        for k,s,marg in zip(keys,score,p,strict=True):
            ai,bi=linear_sum_assignment(-s)
            assert all(lookup[k][u]==v and lookup[k][v]==u for u,v in zip(a[ai],b[bi],strict=True))
            matrices[k][a]=moments(marg,right_attrs)
            matrices[k][b]=moments(marg.T,left_attrs)
        endpoints.append(np.c_[np.repeat(a,m),np.tile(b,m)])
        probs.append(p.reshape(3,-1))
    assert start==len(logits) and residual<1e-10
    q=np.array(sorted(full))
    features={k:v[groups] for k,v in matrices.items()}
    info=dict(windows=len(cells),max_side=max(sizes),windows_by_side_size=sizes,explicit_enumeration_cells=enum_n,
              hard_maps_match_all_modes=True,maximum_enumeration_error=worst,maximum_stochastic_error=residual,
              mean_max_probability={k:float(np.nanmean(v[q,-1])) for k,v in matrices.items()},
              mean_normalized_entropy={k:float(np.nanmean(v[q,-2])) for k,v in matrices.items()},
              no_partner_rows=int(np.isnan(features['real'][:,-1]).sum()))
    return features,np.vstack(endpoints),np.concatenate(probs,axis=1),info
