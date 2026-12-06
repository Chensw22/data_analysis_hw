"""Fit a fixed conflict resolver on out-of-fold XTab predictions with whole-booking cross-fitting."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.xtab_full_training_d06.evaluate import read
from experiments.xtab_d06.evaluate import metrics,paired

OUT=ROOT/"artifacts/xtab_consensus_gate_d06"
REPORT=ROOT/"reports/xtab_consensus_gate_d06"
MODES=("detail","aggregate","shuffle")


def log_odds(p):
    return logit(np.clip(np.asarray(p,dtype=float),1e-7,1-1e-7))


def design(members,small,large):
    center=members.mean(0)
    raw=np.concatenate([small,large],axis=0)
    ballots=raw>=.5
    eligible=(ballots==ballots[0]).all(0)&(ballots[0]!=(center>=.5))
    az,bz,al,bl=np.abs(log_odds(raw))
    avg=(az+bz+al+bl)/4
    parent=np.abs(log_odds(center))
    strength=np.column_stack((avg,parent))
    features=np.column_stack((avg-parent,(avg+parent)/2,np.ptp(log_odds(members),axis=0),
                              (-az+bz-al+bl)/4,(-az-bz+al+bl)/4,(az-bz-al+bl)/4))
    return eligible,ballots[0],features,strength


def fit_one(mode,features,strength,outcome,fit,test_features,seed):
    x=features[fit].copy()
    q=test_features
    y=outcome[fit].astype(int)
    shuffled=0
    if mode=="aggregate":
        x,q=x[:,:1],q[:,:1]
    elif mode=="shuffle":
        rng=np.random.default_rng(seed)
        cond=strength[fit]>np.median(strength[fit],axis=0)
        cells=2*cond[:,0]+cond[:,1]
        for cell in np.unique(cells):
            ix=np.flatnonzero(cells==cell)
            donor=rng.permutation(ix)
            x[ix,3:]=x[donor,3:]
            shuffled+=int(np.sum(ix!=donor))
    if np.unique(y).size<2:
        positive=(1+y.sum())/(2+len(y))
        return np.full(len(q),positive),dict(smoothed_intercept=float(positive),shuffled=shuffled)
    scale=StandardScaler().fit(x)
    model=LogisticRegression(C=.25,solver='lbfgs',max_iter=500)
    model.fit(scale.transform(x),y)
    assert model.n_iter_[0]<500
    probability=model.predict_proba(scale.transform(q))[:,1]
    return probability,dict(coef=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),shuffled=shuffled)


def history(ids,y,known):
    from experiments.author_ensemble_forecasts_d05.coverage import remaining
    from experiments.causilo_joint_4096_d05 import coverage_d06 as past
    from experiments.independent_booking_partition_d05.coverage import Ballots
    from experiments.receipt_index_directions_d05.run import get_rows
    _,held,vote,eligible=remaining()
    rows=np.flatnonzero(known)
    np.testing.assert_array_equal(ids[rows],held)
    old=Ballots(rows,vote)
    versions=json.loads((past.REPORT/'results.json').read_text())['inputs']
    comb=json.loads((past.comb.REPORT/'retired_weight.json').read_text())['preserved']
    for k in range(5):
        tag=f'fold{k}'
        t,q=get_rows(tag)
        alternatives,_=past.read(tag,t,q,ids,y,versions[tag],comb)
        for name,p in alternatives.items():old.save('earlier',name,q,p)
    assert all(s.all() for s in old.seen.values())
    actual=eligible&~np.logical_or.reduce(list(old.dissent.values()))
    flagged=np.zeros((2,len(y)),dtype=bool)
    flagged[0,rows]=actual&(vote!=y[rows])
    flagged[1,rows]=actual&(vote==y[rows])
    np.testing.assert_array_equal(flagged.sum(1),[145,2698])
    historical_vote=np.zeros(len(y),dtype=bool)
    historical_vote[rows]=vote
    return flagged,historical_vote


def main():
    ids,y,members,known,later=load_members()
    parent=members.mean(0)[:len(y)]
    bookings=ids[:len(y)].astype('U4')
    with np.load(ROOT/'artifacts/xtab_d06/pilot.npz') as z:
        pilot=np.zeros(len(y),dtype=bool)
        pilot[z['query']]=True
        np.testing.assert_array_equal(ids[z['query']],z['query_ids'])
    pilot_book=np.isin(bookings,bookings[pilot])
    outer=np.full(len(y),-1);inner=np.full(len(y),-1)
    eligible=np.zeros(len(y),bool);direction=np.zeros(len(y),bool)
    results={name: parent.copy() for name in MODES}
    audits=[]
    xtab_ballots=np.zeros((4,len(y)),dtype=bool)
    input_signatures={}
    for k in range(5):
        q,s,l=read(f'fold{k}',ids)
        e,xt,x,st=design(members[:,q],s,l)
        xtab_ballots[:,q]=np.concatenate([s,l],axis=0)>=.5
        for model_dir in ('xtab_d06','xtab_full_training_d06'):
            src=ROOT/f'artifacts/{model_dir}/fold{k}.npz'
            input_signatures[str(src.relative_to(ROOT))]=hashlib.sha256(src.read_bytes()).hexdigest()
        assert (outer[q]==-1).all()
        outer[q]=k;eligible[q]=e;direction[q]=xt
        local=np.flatnonzero(e)
        target=xt==y[q]
        for j,(a,b) in enumerate(GroupKFold(3).split(local,groups=bookings[q[local]])):
            fit,test=local[a],local[b]
            fit=fit[~pilot_book[q[fit]]]
            assert not np.intersect1d(bookings[q[test]],bookings[q[fit]]).size
            assert not np.isin(bookings[q[fit]],bookings[pilot]).any()
            assert np.all(inner[q[test]]==-1)
            inner[q[test]]=j
            entry=dict(outer=k,inner=j,nfit=len(fit),ntest=len(test),fit_bookings=len(set(bookings[q[fit]])),
                       test_bookings=len(set(bookings[q[test]])),fit_positive=int(target[fit].sum()),models={})
            for name in MODES:
                conf,m=fit_one(name,x,st,target,fit,x[test],66128+30*k+j)
                assert np.isfinite(conf).all()
                results[name][q[test]]=np.where(xt[test],conf,1-conf)
                entry['models'][name]=m
            audits.append(entry)
    np.testing.assert_array_equal(outer>=0,known)
    np.testing.assert_array_equal(outer==4,later)
    np.testing.assert_array_equal(inner>=0,eligible)
    for p in results.values():
        np.testing.assert_array_equal(p[~eligible],parent[~eligible])
    (wrong,correct),historical_vote=history(ids,y,known)
    old_vote_audit={}
    for name,mask,expected in (('previously_wrong',wrong,3),('previously_correct',correct,7)):
        original=mask&(xtab_ballots[1]!=historical_vote)
        assert int(original.sum())==expected
        other_disagreement=xtab_ballots[[0,2,3]][:,original]!=historical_vote[original]
        old_vote_audit[name]=dict(original_small_pretrained_votes=expected,
                                  extra_xtab_support_counts=np.bincount(other_disagreement.sum(0),minlength=4).tolist(),
                                  small_zero_support=int(other_disagreement[0].sum()),
                                  large_zero_support=int(other_disagreement[1].sum()),
                                  large_pretrained_support=int(other_disagreement[2].sum()),
                                  parent_differs_from_historical=int(((parent[mask]>=.5)!=historical_vote[mask]).sum()))
    masks={'all':known,'excluding_pilot':known&~pilot,'excluding_pilot_bookings':known&~pilot_book,
           'late':later,'pilot':pilot,'historical_wrong':wrong,'historical_correct':correct,
           **{f'fold{i}':outer==i for i in range(5)}}
    results['always_xtab']=np.where(eligible,direction.astype(float),parent)
    scored={}
    for key,m in masks.items():
        record=dict(n=int(m.sum()),eligible=int((m&eligible).sum()),eligible_bookings=len(set(bookings[m&eligible])),
                    eligible_true_xtab=int((m&eligible&(direction==y)).sum()),parent=metrics(y[m],parent[m]),arms={})
        for name,p in results.items():
            delta=paired(y[m],p[m],parent[m])
            record['arms'][name]=dict(metrics=metrics(y[m],p[m]),paired=delta,switched=delta['fixed']+delta['lost'])
        record['detail_vs_controls']={n:paired(y[m],results['detail'][m],results[n][m]) for n in ('aggregate','shuffle')}
        scored[key]=record
    ex=scored['excluding_pilot'];net=lambda s,n:s['arms'][n]['paired']['net']
    passed=net(scored['all'],'detail')>0 and net(scored['late'],'detail')>=0 and net(ex,'detail')>max(0,net(ex,'aggregate'),net(ex,'shuffle'))
    signature=hashlib.sha256((REPORT/'protocol.json').read_bytes()).hexdigest()
    np.savez_compressed(OUT/'held.npz',ids=ids[:len(y)],y=y,known=known,outer=outer,inner=inner,
                        eligible=eligible,xtab=direction,parent=parent,protocol=signature,**results)
    summary=dict(protocol_sha256=signature,scopes=scored,fit_audits=audits,qualifies=bool(passed),
                 matching_earlier_native_vote=old_vote_audit,input_hashes=input_signatures)
    (REPORT/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
    print({k:(s['n'],s['eligible'],{n:net(s,n) for n in MODES}) for k,s in scored.items()},passed)


if __name__=='__main__':
    with threadpool_limits(1):main()
