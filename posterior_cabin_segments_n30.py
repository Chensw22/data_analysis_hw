"""Average abrupt cabin-risk boundaries over a tree of possible partitions."""
import json

import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss
from scipy.special import expit, logit, logsumexp
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from paired_view_interactions_n28 import matrices
from tabicl_pair_evidence_n30 import OUT as ARCHIVE, TAGS
from crossfit_pairwise_manifest_evidence_n30 import OUT as FOLDS

OUT=ART/'nov30_posterior_cabin_segments'
REPORT=ROOT/'reports/nov23_matched_learning_curve/posterior_cabin_segments_n30.json'
LEAVES=32
SHIFTS, PRIOR=hermgauss(15)
SHIFTS=SHIFTS*np.sqrt(2)*.85
PRIOR=PRIOR/np.sqrt(np.pi)


def posterior(bins, offset, target, weight):
    # Integrate the Bernoulli likelihood for a constant log-odds offset in each
    # segment. The competing model divides it into two independent child segments.
    ll=target[:,None]*SHIFTS-(np.logaddexp(0,offset[:,None]+SHIFTS)-np.logaddexp(0,offset)[:,None])
    mass=np.zeros((2*LEAVES,len(PRIOR)))
    np.add.at(mass,LEAVES+bins,weight[:,None]*ll)
    for node in range(LEAVES-1,0,-1):
        mass[node]=mass[2*node]+mass[2*node+1]
    marginal=logsumexp(mass+np.log(PRIOR),axis=1)
    density=np.exp(mass+np.log(PRIOR)-marginal[:,None])
    evidence=marginal.copy()
    stop=np.ones(2*LEAVES)
    for node in range(LEAVES-1,0,-1):
        split=evidence[2*node]+evidence[2*node+1]+np.log(.35)
        leaf=marginal[node]+np.log(.65)
        evidence[node]=np.logaddexp(leaf,split)
        stop[node]=np.exp(leaf-evidence[node])
    mixture=np.zeros_like(density)
    remaining=np.zeros(len(stop));remaining[1]=1
    for node in range(1,2*LEAVES):
        mixture[node]=mixture[node//2]+remaining[node]*stop[node]*density[node]
        if node<LEAVES:
            remaining[2*node:2*node+2]=remaining[node]*(1-stop[node])
    np.testing.assert_allclose(mixture[LEAVES:].sum(1),1.,atol=1e-10)
    return mixture[LEAVES:]


def geometry(frame):
    cabin=frame.Cabin.str.split('/',expand=True)
    lane=(cabin[0]+cabin[2]).fillna('?').to_numpy(str)
    number=pd.to_numeric(cabin[1]).fillna(-1).to_numpy(int)
    bins=np.zeros(len(frame),int);sham=bins.copy()
    rng=np.random.default_rng(38399)
    for loc in np.unique(lane[lane!='?']):
        mask=lane==loc
        vals=np.unique(number[mask])
        actual=np.minimum(LEAVES-1,LEAVES*vals//(vals.max()+1))
        bins[mask]=actual[np.searchsorted(vals,number[mask])]
        sham[mask]=rng.permutation(actual)[np.searchsorted(vals,number[mask])]
    return lane,bins,sham


def fit(x,full,lane,bins,sham,kind,g,y,t,q):
    assert not np.isin(g[t],g[q]).any()
    reps=[]
    for a,b in GroupKFold(2,shuffle=True,random_state=38041).split(t,groups=g[t]):
        grow=t[a];bank=t[b]
        assert not np.isin(g[grow],g[bank]).any()
        model=tree().fit(x[grow],y[grow])
        off=model.predict(x[bank],raw_score=True);z=model.predict(x[q],raw_score=True)
        exposure=pd.Series(g[bank]).map(pd.Series(g[bank]).value_counts()).to_numpy()
        direct=tree().fit(full[grow],y[grow]).predict(full[q],raw_score=True)
        prob=expit(z[:,None]+SHIFTS)
        values=[z,direct]
        for address,by_kind in ((sham,False),(bins,False),(sham,True),(bins,True)):
            result=z.copy()
            for loc in np.unique(lane[q]):
                if loc=='?':continue
                for cat in (range(4) if by_kind else (-1,)):
                    donors=(lane[bank]==loc)&((kind[bank]==cat)|(cat==-1))
                    asks=(lane[q]==loc)&((kind[q]==cat)|(cat==-1))
                    if not donors.any() or not asks.any():continue
                    w=1/exposure[donors]
                    mix=posterior(address[bank[donors]],off[donors],y[bank[donors]],w)
                    at=(mix[address[q[asks]]]*prob[asks]).sum(1)
                    result[asks]=logit(at.clip(1e-8,1-1e-8))
            values.append(result)
        reps.append(np.column_stack(values))
    return np.stack(reps)


def run():
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    with np.load(ARCHIVE/'reference.npz') as z:
        ids=z['ids'];y=z['y'];base=z['incumbent'];elig=z['eligible'];conf=z['conf']
        masks={k:z[k] for k in ('all','later','persistent')}
    np.testing.assert_array_equal(frame.PassengerId.to_numpy(str),ids)
    n=len(y);idx=pd.Index(ids);groups=frame.PassengerId.str[:4].to_numpy()
    with np.load(ART/'nov30_broad_repair_frontier/aligned.npz') as z:
        np.testing.assert_array_equal(ids,z['ids'])
        hardest=z['scope'] & ~z['any']
    masks['unrecovered']=hardest[:n]
    reg,bills,berth,party=matrices(frame)
    lane,bins,sham=geometry(frame)
    x=np.c_[reg,bills,party,pd.get_dummies(lane,dtype=float)]
    full=np.c_[x,berth]
    money=frame[FEES].gt(0).to_numpy()
    kind=money[:,[1,2]].any(1).astype(int)+2*money[:,[0,3,4]].any(1)
    votes={};OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        scores=np.full((2,len(ids),6),np.nan)
        for k in range(8):
            with np.load(FOLDS/f'{tag}_{k}.npz') as f:
                t=f['t'];q=idx.get_indexer(f['ids'])
                np.testing.assert_array_equal(f['labels'],y[t])
                assert (q>=0).all() and np.isnan(scores[:,q]).all()
            scores[:,q]=fit(x,full,lane,bins,sham,kind,groups,y,t,q)
        assert np.isfinite(scores).all()
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=scores)
        signed=scores*np.where(base,-1.,1.)[None,:,None]
        raw,direct,fake,real,sham_kind,local=signed.mean(0).T
        scope=elig&(lane!='?')
        flags=dict(segment=real>0,receipt_region=local>0,over_sham=(local>0)&(local-sham_kind>conf),
                   both_over_sham=(real>0)&(local>0)&(np.minimum(real-fake,local-sham_kind)>conf),
                   beats_direct=(local>0)&(direct<=0)&(local>sham_kind)&(real>fake),
                   geography_only=(real>0)&(fake<=0)&(raw<=0),matched_reversal=(local>0)&(sham_kind<=0)&(raw<=0))
        votes[tag]={k:scope&v for k,v in flags.items()}
    branches=list(votes.values())
    votes['majority']={k:np.stack([row[k] for row in branches]).sum(0)>=2 for k in branches[0]}
    def measure(v):
        return dict(**{k:count(v[:n],m,y!=base[:n]) for k,m in masks.items()},test=int(v[n:].sum()),
                    hardest_test=int((hardest[n:]&v[n:]).sum()))
    result={tag:{k:measure(v) for k,v in flags.items()} for tag,flags in votes.items()}
    result['method']='Whole-order splits. Separate orders train the baseline and estimate piecewise constant risk offsets. '
    result['method']+='Integrate every dyadic segmentation within each deck-side using posterior stop/split probabilities. '
    result['method']+='Compare true and randomly permuted cabin positions, globally and by recorded receipt type.'
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    print(result['majority'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
