"""Use conditional payer-set likelihoods given the observed bill totals in a shared cabin."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count
from blind_neural_kernel_benchmark_d01 import allocation
from five_scored_releases_d01 import load
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices

OUT=ART/'dec01_same_cabin_payers'
REPORT=ROOT/'reports/nov23_matched_learning_curve/infer_same_cabin_payers_d01.json'


def prepare(f):
    booking=f.PassengerId.str[:4]
    # Treat each unrecorded cabin as a separate unit; missing room codes do not identify roommates.
    cabin=f.Cabin.fillna(f.PassengerId)
    groups=f.groupby([booking,cabin],sort=False).indices
    reg,_,berth,_=matrices(f)
    charges=f[FEES].to_numpy()
    paid=charges>0
    sleeping=f.CryoSleep.eq(True).to_numpy()
    child=f.Age.lt(13).to_numpy()
    age=f.Age.fillna(28).to_numpy()/35
    position=f.PassengerId.str[5:].astype(int).to_numpy()
    roles=np.column_stack((np.ones(len(f)),age,child,sleeping,f.CryoSleep.isna(),f.VIP.eq(True),
                           position/4,f.HomePlanet.eq('Earth')))
    group_info=np.empty((len(f),18))
    parts=[]
    for members in groups.values():
        amt=charges[members]
        group_info[members]=np.r_[len(members),sleeping[members].mean(),child[members].mean(),
                                  np.log1p(np.nansum(amt,axis=0)),np.sum(amt>0,axis=0),np.isnan(amt).sum(0)]
        choices=[]
        for j in range(len(FEES)):
            known=np.isfinite(amt[:,j]); observed=amt[:,j]>0; k=int(observed.sum())
            if k==0 or k==known.sum():continue
            alternatives=list(combinations(np.flatnonzero(known),k))
            delta=np.zeros((len(alternatives),len(members)))
            for r,indices in enumerate(alternatives):
                delta[r,list(indices)]=1.
            delta-=observed
            choices.append((j,delta))
        if choices:parts.append((members,choices))
    base=np.c_[reg,berth,position,group_info]
    return roles,base,np.c_[base,paid,np.isnan(charges)],parts


def fit(parts,roles,y,sham):
    rng=np.random.default_rng(61727)
    banks=[[] for _ in FEES]
    for m,choices in parts:
        labels=rng.permutation(y[m]) if sham else y[m]
        x=np.c_[roles[m],roles[m]*labels[:,None]]
        for j,delta in choices:
            banks[j].append(delta@x)
    weights=[]
    for bank in banks:
        edges=np.r_[0,np.cumsum([len(z) for z in bank])]
        owner=np.repeat(np.arange(len(bank)),np.diff(edges))
        x=np.vstack(bank)
        def loss(w):
            s=x@w
            mx=np.maximum.reduceat(s,edges[:-1])
            num=np.exp(s-mx[owner])
            den=np.add.reduceat(num,edges[:-1])
            return (mx+np.log(den)).sum()+3*np.dot(w,w), x.T@(num/den[owner])+6*w
        mdl=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1.e-9})
        if not mdl.success:raise RuntimeError(mdl.message)
        weights.append(mdl.x)
    return np.asarray(weights)


def posterior(m,choices,roles,weights,p):
    states=((np.arange(1<<len(m))[:,None]>>np.arange(len(m)))&1).astype(float)
    prior=states@(np.log(p)-np.log1p(-p))
    ll=np.zeros(len(states))
    for j,delta in choices:
        common,shift=np.split(weights[j],2)
        utility=roles[m]@common + states*(roles[m]@shift)
        ll-=logsumexp(utility@delta.T,axis=1)
    # One control treats services as a single effective observation to avoid counting
    # several facility entries paid by the same companion as independent evidence.
    return [softmax(prior+ll/strength)@states for strength in (1,len(choices))]


def main():
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    ids,y,parent,known,later,five,hard=load();n=len(y)
    np.testing.assert_array_equal(ids,f.PassengerId.to_numpy(str))
    g=f.PassengerId.str[:4].to_numpy()
    roles,base,direct,parts=prepare(f)
    eligible=np.zeros(len(ids),bool)
    for m,_ in parts:eligible[m]=True
    zero=~f[FEES].gt(0).any(axis=1).to_numpy()
    plans={};quality={}
    OUT.mkdir(exist_ok=True)
    for tag in ('dec01-payer-70513','dec01-payer-85133','contiguous'):
        order,inv=np.unique(g,return_inverse=True)
        fold=np.minimum(4,5*inv//len(order)) if tag=='contiguous' else allocation(g,tag,5)
        scores=np.full((len(ids),6),np.nan)
        for k in range(5):
            t=np.flatnonzero(fold[:n]!=k);q=np.flatnonzero(fold==k)
            assert not np.isin(g[q],g[t]).any()
            prior=boost().fit(base[t],y[t]).predict_proba(base[q])[:,1].clip(.001,.999)
            raw=boost().fit(direct[t],y[t]).predict_proba(direct[q])[:,1]
            scores[q]=np.c_[prior,raw,prior,prior,prior,prior]
            donors=[p for p in parts if p[0][0]<n and fold[p[0][0]]!=k]
            queries=[p for p in parts if fold[p[0][0]]==k]
            for sham in (False,True):
                w=fit(donors,roles,y,sham)
                for m,choices in queries:
                    joint,tempered=posterior(m,choices,roles,w,scores[m,0])
                    scores[m,2+2*sham]=joint
                    scores[m,3+2*sham]=tempered
        assert np.isfinite(scores).all()
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=scores,eligible=eligible)
        prior,raw,real,tempered,sham,sham_tempered=((scores>=.5)!=parent[:,None]).T
        plans[tag]=dict(joint=eligible&real,tempered=eligible&tempered,
                        only_real=eligible&real&~prior&~sham,
                        both_real=eligible&real&tempered&~prior&~sham&~sham_tempered,
                        independent=eligible&real&tempered&~prior&~raw&~sham&~sham_tempered,
                        corroborated=eligible&real&tempered&raw&~prior&~sham&~sham_tempered)
        h=eligible[:n]
        quality[tag]=dict(accuracy=np.mean((scores[:n][h]>=.5)==y[h,None],axis=0).tolist(),
                          brier=np.mean((scores[:n][h]-y[h,None])**2,axis=0).tolist())
        print(tag,quality[tag],flush=True)
    fits=list(plans.values())
    plans['repeat']={k:np.stack([s[k] for s in fits]).sum(0)>=2 for k in fits[0]}
    areas=dict(all=eligible,five=five&eligible,shared=hard&eligible,shared_unbilled=hard&eligible&zero)
    def stats(v,m):
        s=v&m
        return dict(all=count(s[:n],known,y!=parent[:n]),later=count(s[:n],later,y!=parent[:n]),test=int(s[n:].sum()))
    report={tag:{k:{r:stats(v,m) for r,m in areas.items()} for k,v in bank.items()} for tag,bank in plans.items()}
    report.update(quality=quality,coverage={k:stats(v,v) for k,v in areas.items()},informative_cabins=len(parts),
                  method='For every recorded cabin in each booking, condition on each service\'s entire total and '
                  'number of recorded payers. Given a hypothetical outcome vector, model which travellers carry '
                  'those observed charges among all feasible subsets. Integrate all possible outcomes in the cabin. '
                  'The matched control shuffles outcomes only within training cabins. This tests association with '
                  'the registered payer, without assuming a known identity for the actual consumer.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(report['coverage'],report['repeat'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):main()
