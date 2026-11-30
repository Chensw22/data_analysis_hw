"""Detect overconfidence by the relative ordering of model scores while the final class stays unchanged."""
import json
from itertools import combinations

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from dissent_likelihood_transfer_n27 import splits
from joint_booking_interactions_n30 import OUT as BOOKING
from three_tied_releases_n30 import data


def rank_fields(scores,bank,ix):
    ranked=np.empty((len(ix),scores.shape[1]))
    for j,column in enumerate(scores.T):
        ref=np.sort(column[bank])
        ranked[:,j]=(np.searchsorted(ref,column[ix],side='left')+np.searchsorted(ref,column[ix],side='right')+1)/(2*(len(ref)+1))
    return ranked


def contrast(bits,target):
    a=bits[target].sum(0);b=bits[~target].sum(0)
    return (a+2)/(target.sum()+4)-(b+2)/((~target).sum()+4)


def select(rank,wrong):
    left,right=np.triu_indices(rank.shape[1],1)
    bits=rank[:,left]>rank[:,right]
    effect=contrast(bits,wrong)
    chosen=[];occupied=set()
    for j in np.argsort(-abs(effect),kind='stable'):
        a,b=left[j],right[j]
        if a in occupied or b in occupied:continue
        chosen.append((a,b) if effect[j]>=0 else (b,a))
        occupied.update((a,b))
        if len(chosen)==5:break
    return np.array(chosen)


def pair_features(rank,pairs):
    a,b=pairs.T
    ordering=rank[:,a]>rank[:,b]
    return np.c_[ordering.mean(1),(rank[:,a]-rank[:,b]).mean(1)]


def fit(scores,conf,b,paid,wrong,select_ids,cal,query):
    ix=np.r_[select_ids,cal,query];ns,nc=len(select_ids),len(cal)
    side=np.where(b,-1.,1.)[:,None]
    oriented=(scores-.5)*side
    fields=[np.zeros((len(ix),2)) for _ in range(3)]
    shuf=np.random.default_rng(31217).permutation(scores.shape[1])[:10].reshape(5,2)
    for direction in (False,True):
        bank=select_ids[b[select_ids]==direction]
        h=np.flatnonzero(b[ix]==direction)
        r=rank_fields(oriented,bank,ix[h])
        builder=h<ns
        pairs=select(r[builder],wrong[bank])
        fields[0][h]=pair_features(r,pairs)
        fields[1][h]=pair_features(r,shuf)
        # The component score control keeps the same selected model columns and
        # collapses each side before comparison instead of counting pairwise wins.
        a,bb=pairs.T
        fields[2][h]=np.c_[r[:,a].mean(1),r[:,bb].mean(1)]
    base=np.c_[conf[ix].clip(0,5),np.minimum(conf[ix],1),b[ix],paid[ix],conf[ix].clip(0,5)*b[ix]]
    ans=[]
    for x in [base,np.c_[base,fields[0]],np.c_[base,fields[1]],np.c_[base,fields[2]]]:
        dev=x[ns:ns+nc]
        mu=dev.mean(0);sd=dev.std(0).clip(.2)
        model=LogisticRegression(C=.3,max_iter=350).fit((dev-mu)/sd,wrong[cal])
        ans.append(model.decision_function((x[ns+nc:]-mu)/sd))
    return np.column_stack(ans)


def run():
    f,y,g,ids,folds,conf,base,masks,_,same=data();n=len(y)
    paid=f[FEES].gt(0).any(axis=1).to_numpy()
    outer=folds['random']
    with np.load(ART/'nov26_latent_passenger_difficulty/panel.npz') as z:
        for key,v in [('passenger',ids),('fold',outer),('y',y)]:np.testing.assert_array_equal(z[key],v)
        scores=z['scores']
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);blind=z['blind']
    all_groups=f.PassengerId.str[:4].to_numpy()
    test_groups=np.unique(all_groups[n:])
    rng=np.random.default_rng(31357)
    coding=dict(zip(test_groups,rng.integers(0,32,size=len(test_groups))))
    held_test=np.array([coding[v] for v in all_groups[n:]])
    report={};out=ART/'nov30_order_of_model_confidence';out.mkdir(exist_ok=True)
    for tag,mode in [('random','random'),('ordered','contiguous')]:
        sub=splits(g,outer,mode)
        b=base[tag];wrong=b[:n]!=y
        valid=masks[tag]['all']&same[tag][:n]
        risk=np.full((len(ids),4),np.nan)
        for k in range(8):
            for j in range(4):
                q=np.r_[np.flatnonzero((outer==k)&(sub==j)&valid),n+np.flatnonzero(held_test==4*k+j)]
                estimates=[]
                for c in [(j+1)%4,(j+2)%4,(j+3)%4]:
                    bank=np.flatnonzero((outer==k)&(sub!=j)&(sub!=c)&valid)
                    cal=np.flatnonzero((outer==k)&(sub==c)&valid)
                    assert not np.isin(all_groups[bank],all_groups[np.r_[cal,q]]).any()
                    assert not np.isin(all_groups[cal],all_groups[q]).any()
                    estimates.append(fit(scores,conf,b,paid,wrong,bank,cal,q))
                risk[q]=np.mean(estimates,axis=0)
        use=np.r_[valid,same[tag][n:]]
        assert np.isfinite(risk[use]).all()
        c,real,fake,marginal=risk.T
        rules=dict(ranking=real>0,new=(real>0)&(c<=0),over_shuffle=(real>0)&(c<=0)&(fake<=0),
                   ordering_only=(real>0)&(marginal<=0)&(fake<=0)&(c<=0))
        rows={}
        for key,flag in rules.items():
            flag &=use
            row={s:count(flag[:n],m,wrong) for s,m in dict(all=valid,six_unreached=blind[:n],fresh=masks[tag]['new_orders']).items()}
            row.update(test=int(flag[n:].sum()),test_blind=int((flag&blind)[n:].sum()))
            rows[key]=row
        report[tag]=rows
        np.savez_compressed(out/f'{tag}.npz',ids=ids,y=y,risks=risk)
        print(tag,rows,flush=True)
    report['method']='Within a common excluded original model fold and each incumbent class, learn five disjoint pairs of model families whose relative percentile rankings distinguish prior errors from correct decisions. Select on two quarters of bookings, calibrate on a third quarter and evaluate on the fourth, rotating the calibration quarter. Controls use the original confidence, randomly paired families, or averaged component scores. Each test booking is routed to one matching calibration size; base archive test scores reuse full fits. Two inner orderings share labels and frozen expert scores.'
    (ROOT/'reports/nov23_matched_learning_curve/order_of_model_confidence_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
