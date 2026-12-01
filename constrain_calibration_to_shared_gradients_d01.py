"""Check whether calibration gradients that agree across booking regions transfer."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

TAGS = ('gradient-23291', 'gradient-81709', 'contiguous')
ARMS = ('native', 'pooled', 'shared_regions', 'random_regions')
OUT = ART/'dec01_constrain_calibration_to_shared_gradients'
REPORT = ROOT/'reports/nov23_matched_learning_curve/constrain_calibration_to_shared_gradients_d01.json'


def matched_pilot(x, y, groups, train, query, bank):
    learn = np.full(len(train), np.nan)
    asked = []
    assert not np.isin(groups[train], groups[query]).any()
    for j in range(3):
        mask = bank[train] == j
        fit = train[~mask]
        validate = train[mask]
        assert not np.isin(groups[fit],groups[validate]).any()
        model = boost().fit(x[fit],y[fit])
        learn[mask] = model.predict_proba(x[validate])[:,1]
        asked.append(model.predict_proba(x[query])[:,1])
    assert np.isfinite(learn).all()
    return tuple(logit(v.clip(.005,.995)) for v in (learn,np.mean(asked,axis=0)))


def update(x, y, offset, query, prior, environments, gate):
    pred = np.zeros(x.shape[1])
    momentum = np.zeros_like(pred)
    squares = np.zeros_like(pred)
    groups = np.unique(environments)
    banks = [environments == g for g in groups]
    counts = np.asarray([part.sum() for part in banks])
    support = np.stack([x[v].std(0) > .04 for v in banks])
    support[:,0] = True
    valid_steps = []
    for k in range(180):
        residual = expit(offset + x@pred) - y
        gradients = np.stack([x[part].T@residual[part]/n for part,n in zip(banks,counts,strict=True)])
        pooled = counts@gradients/counts.sum()
        if gate:
            agreement = ((np.sign(pooled)[None,:] == np.sign(gradients)) & support).sum(0)
            possible = support.sum(0)
            # A feature can be unstable across regions only when at least two
            # regions actually contain variation in that feature.
            stable = (agreement >= np.ceil(.65*possible)) | (possible < 2)
        else:
            stable = np.ones(len(pooled),bool)
        valid_steps.append(stable.mean())
        steps = pooled*stable + .04*pred
        momentum = .9*momentum + .1*steps
        squares = .995*squares + .005*steps**2
        pred -= .012 * (momentum/(1-.9**(k+1))) / (np.sqrt(squares/(1-.995**(k+1)))+1.e-8)
    return prior+query@pred, float(np.mean(valid_steps))


def run():
    ids,y,parent,known,late,common,persistent,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')], ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId)
    group=frame.PassengerId.str[:4].astype(int).to_numpy()
    covariates=np.column_stack(matrices(frame))
    quarters=np.searchsorted(np.quantile(np.unique(group),[.25,.5,.75]),group)
    early=~np.isin(group[:n],np.unique(group[:n][late]))
    paid=frame[FEES].gt(0).to_numpy()
    styles=np.column_stack([~paid.any(1),paid[:,[1,2]].any(1)&paid[:,[0,3,4]].any(1),
                            frame.CryoSleep.eq(True).to_numpy()])
    wrong=parent[:n]!=y
    areas=dict(all=known,common=known&common[:n],persistent=known&persistent[:n],late=late)
    def stats(v):
        return {key:count(v[:n],m,wrong) for key,m in areas.items()}|{'test':int(v[n:].sum())}
    partitions={}
    repeated=[]
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        fold=quarters if tag=='contiguous' else allocation(group,tag,4)
        bank=allocation(group,tag+'nested',3)
        sham=allocation(group,tag+'shamregions',4)
        scores=np.full((len(ids),len(ARMS)),np.nan)
        fractions=[]
        for k in range(4):
            t=np.flatnonzero(early&(fold[:n]!=k))
            q=np.flatnonzero(fold==k)
            p0,pq=matched_pilot(covariates,y,group,t,q,bank)
            mean=covariates[t].mean(0)
            scale=np.maximum(covariates[t].std(0),.2)
            centered=((covariates[np.r_[t,q]]-mean)/scale).clip(-4,4)
            all_p=np.r_[p0,pq]
            design=np.c_[np.ones(len(all_p)),all_p/4,centered,styles[np.r_[t,q]]*(all_p[:,None]/4)]
            scores[q,0]=pq
            fold_fraction=[]
            for i,(env,gated) in enumerate(((quarters,False),(quarters,True),(sham,True)),start=1):
                scores[q,i],f=update(design[:len(t)],y[t],p0,design[len(t):],pq,env[t],gated)
                fold_fraction.append(f)
            fractions.append(fold_fraction)
        assert np.isfinite(scores).all()
        decision=scores>=0
        raw,pooled,regional,random=(decision!=parent[:,None]).T
        rules=dict(regional=regional,new_regional=regional&~raw&~pooled,
                   unique_to_real_regions=regional&~raw&~pooled&~random)
        partitions[tag]=dict(correct=dict(zip(ARMS,(decision[:n][known]==y[known,None]).sum(0).tolist(),strict=True)),
                             mean_fraction_active=np.asarray(fractions).mean(0).tolist(),
                             decisions={key:stats(v) for key,v in rules.items()})
        repeated.append(rules)
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,scores=scores,**rules)
    stable={name:np.stack([rules[name] for rules in repeated]).sum(0)>=2 for name in repeated[0]}
    REPORT.write_text(json.dumps(dict(reference=59199611,arms=ARMS,partitions=partitions,
        repeated={name:stats(v) for name,v in stable.items()},method=
        'Use a whole-booking nested LightGBM offset; compare joint gradient training with updates gated by '
        'direction agreement across actual manifest-order quartiles or equal-probability randomized booking '
        'groups. Features with insufficient variance in a region do not count toward agreement. '
        'All reserved late bookings are held out of both training stages. No leaderboard results inform fitting.'
    ),indent=2)+'\n')
    print({name:stats(v) for name,v in stable.items()},flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
