"""Ask how informative absolute spend is among passengers with the same proportional basket."""
import json
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from paired_view_interactions_n28 import matrices
from parity_receipt_conditioning_n30 import OUT as SPLITS

OUT=ART/'nov30_budget_at_fixed_composition'
REPORT=ROOT/'reports/nov23_matched_learning_curve/infer_budget_at_fixed_composition_n30.json'
DEPTH=5
LEAVES=2**DEPTH


def design(f):
    fees=f[FEES].to_numpy()
    bills=np.nan_to_num(fees)
    total=bills.sum(1)
    shares=bills/np.maximum(total[:,None],1)
    used=bills>0
    values=np.square(shares).sum(1)
    entropy=-(shares*np.log(shares.clip(1e-12))).sum(1)
    concentration=np.c_[shares,np.sort(shares,axis=1)[:,::-1][:,:3],values,entropy]
    reg,_,berth,party=matrices(f)
    face=used@(1<<np.arange(5))
    origin=f.HomePlanet.fillna('?').to_numpy(str)
    # Individual positive/unknown flags convey presence only; no own magnitude enters the prior.
    registry=np.c_[reg,berth,party,used,np.isnan(fees)]
    return registry,concentration,total,face,origin


def same_basket_randomization(t,face,origin,y,groups,seed):
    rng=np.random.default_rng(seed)
    donor=t.copy()
    for rows in pd.DataFrame(dict(face=face[t],origin=origin[t],label=y[t])).groupby(['face','origin','label']).indices.values():
        order=rows[np.argsort(groups[t[rows]],kind='stable')]
        _,sizes=np.unique(groups[t[order]],return_counts=True)
        k=int(sizes.max())
        if 2*k<=len(order):
            donor[order]=t[np.roll(order,rng.integers(k,len(order)-k+1))]
            assert (groups[donor[order]]!=groups[t[order]]).all()
    np.testing.assert_array_equal(np.sort(donor),np.sort(t))
    for v in (face,origin,y):np.testing.assert_array_equal(v[donor],v[t])
    return donor


def expand(x,z,price,edges,labels):
    # Predict five successive binary splits of the observable spending-amount rank.
    # At each level only the preceding branches / their interval may be seen.
    leaf=np.searchsorted(edges[1:-1],price,side='right')
    levels=np.arange(DEPTH)
    step=LEAVES>>(levels+1)
    node=leaf[:,None]//(2*step)
    lo=node*(2*step);hi=lo+2*step
    thresholds=edges[lo+step]
    side=(price[:,None]>=thresholds)
    np.testing.assert_array_equal(side.astype(int),(leaf[:,None]//step)%2)
    ancestry=np.stack([np.broadcast_to(levels,lo.shape),edges[lo],thresholds,edges[hi]],axis=2)
    predictors=np.c_[np.repeat(np.c_[x,z,labels],DEPTH,axis=0),ancestry.reshape(-1,4)]
    return predictors,side


def log_mass(mod,x,z,price,edges):
    out=[]
    for label in (0,1):
        predictors,direction=expand(x,z,price,edges,np.full(len(x),label))
        odds=mod.predict(predictors,raw_score=True).reshape(direction.shape)
        out.append(-np.logaddexp(0,np.where(direction,-odds,odds)).sum(1))
    return np.column_stack(out)


def fit(reg,composition,total,face,origin,y,g,t,q):
    assert not np.isin(g[t],g[q]).any()
    a=t[total[t]>0];h=q[total[q]>0]
    prices=np.log1p(total)
    edges=np.quantile(prices[a],np.linspace(0,1,LEAVES+1))
    # Strict increasing interior cuts guarantee one normalized probability path per budget bin.
    assert np.all(np.diff(edges)>0)
    # Fixed bounds extend the terminal training bins to cover extrapolated test budgets.
    edges[0],edges[-1]=0.,15.
    small=np.empty((len(total),0))
    donor=same_basket_randomization(a,face,origin,y,g,64763)
    assert np.allclose(composition[donor,:5].sum(1)*total[a],total[a])
    own=np.c_[reg,composition]
    prior=tree().fit(own[a],y[a]).predict(own[h],raw_score=True)
    direct=tree().fit(np.c_[own[a],prices[a]],y[a]).predict(np.c_[own[h],prices[h]],raw_score=True)
    out=[];twice=None
    for name,xt,xq in [('basket',small[a],small[h]),('shape',composition[a],composition[h]),
                       ('shuffled',composition[donor],composition[h])]:
        inputs,side=expand(reg[a],xt,prices[a],edges,y[a])
        model=tree().set_params(n_jobs=1,n_estimators=150,num_leaves=20,min_child_samples=45).fit(inputs,side.ravel())
        out.append(log_mass(model,reg[h],xq,prices[h],edges))
        if name=='shape':
            twice=log_mass(model,reg[h],xq,np.log1p(total[h]*2),edges)
    probabilities=np.stack(out,axis=1)
    ratios=np.diff(probabilities,axis=2)[:,:,0]
    double=np.diff(twice,axis=1)[:,0]
    return h,np.c_[prior,direct,prior[:,None]+ratios],probabilities,double-ratios[:,1],float((a!=donor).mean())


def decisions(v,b,conf,paid):
    prior,direct,fixed_face,real,sham=(v*np.where(b,-1.,1.)[:,None]).T
    return {k:flag&paid for k,flag in dict(
        no_amount=prior>0,direct=direct>0,basket=fixed_face>0,actual=real>0,shuffled=sham>0,
        information_from_amount=(direct>0)&(real>0)&(prior<=0),
        composition_specific=(real>0)&(real>fixed_face)&(real>sham)&((fixed_face<=0)|(sham<=0)),
        corroborated=(direct>0)&(real>0)&(real>fixed_face)&(real>sham)&(prior<=0),
        strong_increment=(real>0)&(real-fixed_face>conf)&(real-sham>conf),
    ).items()}


def run():
    start=monotonic()
    with np.load(ART/'nov30_release_and_protocol_disagreement/aligned.npz') as s:
        ids,y,b,known,later=(s[k] for k in ('ids','y','reference','known','later'))
        common=s['historical_quiet']|s['other_common']
        scope=common&~(s['votes'].sum(0)>=2).any(1)
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as s:
        np.testing.assert_array_equal(s['ids'],ids)
        conf=s['conf']
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/k) for k in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(f.PassengerId.to_numpy(str),ids)
    np.testing.assert_array_equal(f.Transported.iloc[:len(y)].to_numpy(bool),y)
    n=len(y);wrong=b[:n]!=y;idx=pd.Index(ids);g=f.PassengerId.str[:4].to_numpy()
    reg,z,total,face,origin=design(f);paid=total>0
    retail=z[:,1]+z[:,2]
    mixed=(retail>0)&(z[:,[0,3,4]].sum(1)>0)
    places=dict(all=np.ones(len(ids),bool),four_agree=common,nine_unopposed=scope,outside=~scope,
                unopposed_positive=scope&paid,unopposed_zero=scope&~paid,unopposed_mixed=scope&mixed,
                unopposed_to_transport=scope&~b,unopposed_to_nontransport=scope&b)
    def summary(flag):
        return {k:dict(**count(flag[:n],mask[:n]&known,wrong),test=int((flag[n:]&mask[n:]).sum()),
                       later=count(flag[:n],mask[:n]&later,wrong)) for k,mask in places.items()}
    inventories={k:dict(local=int((mask[:n]&known).sum()),wrong=int((mask[:n]&known&wrong).sum()),
                        right=int((mask[:n]&known&~wrong).sum()),test=int(mask[n:].sum())) for k,mask in places.items()}
    assert inventories['nine_unopposed']['wrong']==632 and inventories['nine_unopposed']['right']==5213
    OUT.mkdir(exist_ok=True)
    votes,report,diagnostics={},{},{}
    for tag in ('random','ordered','extra'):
        scores=np.full((len(ids),5),np.nan);dens=np.full((len(ids),3,2),np.nan);dbl=np.full(len(ids),np.nan);perm=[]
        for k in range(8):
            with np.load(SPLITS/f'{tag}_{k}.npz') as s:
                t=s['t'];q=idx.get_indexer(s['ids']);np.testing.assert_array_equal(s['labels'],y[t])
            assert (q>=0).all() and not np.isin(g[t],g[q]).any()
            h=q[paid[q]]
            path=OUT/f'{tag}_{k}.npz'
            if not path.exists():
                h2,v,d,up,p=fit(reg,z,total,face,origin,y,g,t,q)
                np.testing.assert_array_equal(h,h2)
                np.savez_compressed(path,ids=ids[h],t=t,y=y[t],scores=v,density=d,doubled=up,permuted=p)
            with np.load(path) as s:
                for key,val in [('ids',ids[h]),('t',t),('y',y[t])]:np.testing.assert_array_equal(s[key],val)
                assert np.isnan(scores[h]).all()
                scores[h],dens[h],dbl[h]=s['scores'],s['density'],s['doubled']
                perm.append(float(s['permuted']))
        np.testing.assert_array_equal(np.isfinite(scores).all(1),paid)
        votes[tag]=decisions(scores,b,conf,paid)
        report[tag]={k:summary(v) for k,v in votes[tag].items()}
        metrics={}
        for k,mask in dict(all_paid=paid,nine_unopposed_paid=scope&paid,retail_dominant=retail>.5,
                           personal_dominant=(retail<.5)&paid,balanced=(retail==.5)&paid).items():
            i=np.flatnonzero(mask[:n]&known)
            ll=dens[i,:,y[i].astype(int)]
            assert ll.shape==(len(i),3)
            metrics[k]=dict(labelled=len(i),accuracy=((scores[i]>0)==y[i,None]).mean(0).tolist(),
                average_log_mass=ll.mean(0).tolist(),median_doubled_transport_log_odds=float(np.median(dbl[i])),
                fraction_doubling_increases_transport_odds=float((dbl[i]>0).mean()))
        diagnostics[tag]=dict(shuffled_fraction=perm,metrics=metrics)
        print(tag,report[tag]['composition_specific']['nine_unopposed'],flush=True)
    repeated={}
    for k in votes['random']:
        ballot=np.stack([v[k] for v in votes.values()]).sum(0)
        for m in (2,3):repeated[f'{m}_{k}']=ballot>=m
    report['replicated']={k:summary(v) for k,v in repeated.items()}
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,reference=b,nine_unopposed=scope,**repeated)
    REPORT.write_text(json.dumps(dict(inventory=inventories,diagnostics=diagnostics,results=report,method=
        'Estimate class-conditional observed log-budget mass in 32 fold-specific quantile bins through their '
        'five successive binary branch probabilities. Hold the positive-service basket, missing fields, '
        'manifest and booking covariates fixed. Compare training with no allocation shape, with the five named '
        'shares, sorted shares, concentration and entropy, or permute those proportions among separate '
        'bookings preserving outcome, origin and exact service basket. Keep every original total and its '
        'amount branch fixed in the placebo. The incremental classifier adds a learned class likelihood ratio '
        'for total to the identical budget-free prior. Separately query exactly twice each observed total '
        'without changing any service proportion. The latter is a model contrast, not a causal effect. '
        'No positive amount means undefined proportions, so all overlays abstain. Accuracy model order: '
        'prior, direct adding budget, basket density, real shape, shuffled; density order: basket, real, shuffled.',
        seconds=monotonic()-start),indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
