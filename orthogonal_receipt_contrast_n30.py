"""Estimate conditional outcome differences for two receipt types after cross-fitting their propensity."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from competing_manifest_triggers_n30 import OUT as TRIGGERS, decisions
from intersect_manifest_triggers_n30 import prior_votes
from joint_booking_interactions_n30 import OUT as BOOKING
from joint_split_search_n30 import OUT as SEARCH
from map_broad_rescue_overlap_n30 import opinion_panels, restore
from paired_view_interactions_n28 import matrices
from three_tied_releases_n30 import data

OUT = ART/'nov30_orthogonal_receipt_contrast'
REPORT = ROOT/'reports/nov23_matched_learning_curve/orthogonal_receipt_contrast_n30.json'


def outcome_contrast(x, full, d, y, t, q, group):
    assert not np.isin(group[t], group[q]).any()
    e, m = np.zeros(len(t)), np.zeros(len(t))
    query = []
    for tr, v in GroupKFold(3, shuffle=True, random_state=38651).split(t, groups=group[t]):
        assert not np.isin(group[t[tr]], group[t[v]]).any()
        # The shared predictor sees the cabin, itinerary and registration, but no
        # personal receipt fields. The full control also sees the five actual fees.
        rows = np.r_[t[v], q]
        a = tree().fit(x[t[tr]], d[t[tr]]).predict_proba(x[rows])[:,1]
        b = tree().fit(x[t[tr]], y[t[tr]]).predict_proba(x[rows])[:,1]
        e[v], m[v] = a[:len(v)], b[:len(v)]
        separate = np.empty(len(q))
        rich = np.empty(len(q))
        for value in (False, True):
            use = t[tr][d[t[tr]]==value]
            match = d[q]==value
            separate[match] = tree().fit(x[use],y[use]).predict_proba(x[q[match]])[:,1]
            rich[match] = tree().fit(full[use],y[use]).predict_proba(full[q[match]])[:,1]
        query.append(np.column_stack([a[len(v):],b[len(v):],separate,rich]))
    exposure = d[t]-e.clip(.01,.99)
    residual = y[t]-m
    weights = exposure**2
    # This minimizes sum((residual - exposure*contrast(x))**2). Report the
    # result as a predictive conditional difference between observed groups.
    learner = lgb.LGBMRegressor(n_estimators=90, num_leaves=9, min_child_samples=55,
                                learning_rate=.04, reg_lambda=3, n_jobs=1, verbosity=-1)
    learner.fit(x[t],residual/exposure,sample_weight=weights)
    constant = np.dot(residual,exposure)/weights.sum()
    heterogeneous = learner.predict(x[q]).clip(-1,1)
    eq,mq,separate,rich = np.mean(query,axis=0).T
    gap = d[q]-eq.clip(.01,.99)
    p0 = (mq+gap*constant).clip(.003,.997)
    p1 = (mq+gap*heterogeneous).clip(.003,.997)
    # Keep a separate-domain tree's rich receipt detail, then add the
    # estimated change relative to its common-covariate separate-domain tree.
    translated = logit(rich.clip(.003,.997))+logit(p1)-logit(separate.clip(.003,.997))
    return np.column_stack([eq,logit(p0),logit(p1),logit(separate),logit(rich),translated])


def rules(raw, parent, confidence):
    propensity = raw[:,0]
    constant, orth, separate, rich, combined = (np.where(parent,-1.,1.)[:,None]*raw[:,1:]).T
    supported = (propensity>.1)&(propensity<.9)
    return dict(direct=orth>0, overlap_direct=supported&(orth>0), common_and_detailed=(orth>0)&(combined>0),
                heterogeneous_crossing=(orth>0)&(constant<=0),
                corroborated_crossing=(orth>0)&(constant<=0)&(combined>0)&(rich<=0),
                exceeds_parent_margin=(orth>0)&(combined>0)&(orth-np.maximum(constant,separate)>confidence))


def run():
    frame,y,_,ids,folds,conf,base,masks,solo,same=data()
    n=len(y)
    groups=frame.PassengerId.str[:4].to_numpy()
    bills=frame[FEES]
    paid=bills.gt(0).to_numpy()
    zero=bills.notna().all(axis=1).to_numpy()&~paid.any(1)
    mixed=paid[:,[0,3,4]].any(1)&paid[:,[1,2]].any(1)
    domain=zero|mixed
    reg,fees,spatial,party=matrices(frame)
    x=np.column_stack([reg,spatial,party])
    full=np.column_stack([x,fees])
    index=pd.Index(ids)
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        blind=z['blind']
    _,v=opinion_panels(frame,y,ids,folds,base,blind,paid.any(1))
    silent=blind[:n]&~v[0][:n].any(1)&~v[1][:n].any(1)
    assert (silent&(base['random'][:n]!=y)).sum()==554
    newer=[]
    for tag,fold in folds.items():
        trigger=restore(TRIGGERS.name,tag,fold,ids,y,np.ones(len(ids),bool))
        ballot=decisions(trigger,base[tag],conf)['both_directions']
        newer.append(np.column_stack([prior_votes(frame,fold,tag,ids,y,base[tag]),ballot])[:n])
    uncorrected=silent&~(newer[0]&newer[1]).any(1)
    assert (uncorrected&(base['random'][:n]!=y)).sum()==522
    remaining_zero=uncorrected&zero[:n]&base['random'][:n]
    remaining_mixed=uncorrected&mixed[:n]&~base['random'][:n]
    assert ((base['random'][:n]!=y)&(remaining_zero|remaining_mixed)).sum()==441
    OUT.mkdir(exist_ok=True)
    gates={};report={};pool={}
    for tag,fold in folds.items():
        raw=np.full((len(frame),6),np.nan)
        for k in range(8):
            t=np.flatnonzero((fold!=k)&domain[:n])
            with np.load(SEARCH/f'{tag}_{k}.npz') as packet:
                q=index.get_indexer(packet['ids'])
                np.testing.assert_array_equal(q[q<n],np.flatnonzero(fold==k))
                assert (q>=0).all()
            q=q[domain[q]]
            file=OUT/f'{tag}_{k}.npz'
            if not file.exists():
                pred=outcome_contrast(x,full,mixed,y,t,q,groups)
                np.savez_compressed(file,ids=ids[q],labels=y[t],train=t,scores=pred)
            with np.load(file) as packet:
                for key,val in [('train',t),('labels',y[t]),('ids',ids[q])]:np.testing.assert_array_equal(packet[key],val)
                raw[q]=packet['scores']
        assert np.isfinite(raw[domain]).all()
        where=same[tag]&((zero&base[tag])|(mixed&~base[tag]))
        gates[tag]={k:where&v for k,v in rules(raw,base[tag],conf).items()}
        idx=np.flatnonzero(domain[:n])
        pool[tag]=dict(trained_target_rows=len(idx),overlap=int(((raw[idx,0]>.1)&(raw[idx,0]<.9)).sum()),
                       propensity_loss=float(log_loss(mixed[idx],raw[idx,0])),
                       loss_constant_heterogeneous_separate_detailed_combined=[
                           float(np.mean(np.logaddexp(0,s)-y[idx]*s)) for s in raw[idx,1:].T])
    gates['repeat']={k:v&gates['ordered'][k]&(base['random']==base['ordered']) for k,v in gates['random'].items()}
    for tag,items in gates.items():
        source='random' if tag=='repeat' else tag
        wrong=base[source][:n]!=y
        known=masks[source]['all']
        zones=dict(all=known,solo=known&solo[:n],group=known&~solo[:n],fresh=masks[source]['new_orders'],
                   zero=known&zero[:n],mixed=known&mixed[:n],silent=silent,
                   remaining_zero=remaining_zero,remaining_mixed=remaining_mixed)
        report[tag]={}
        for k,flag in items.items():
            report[tag][k]={s:count(flag[:n],z,wrong) for s,z in zones.items()}
            report[tag][k]['test']=int(flag[n:].sum())
        print(tag,[(k,a['all'],a['silent'],a['test']) for k,a in report[tag].items()],flush=True)
    report['nuisance']=pool
    report['method']=('Fit a common outcome surface and a propensity for a mixed receipt on shared covariates '
                      'within complete zeros and mixed receipts. Predict outcome residuals by the product of residualized '
                      'receipt status and a heterogeneous tree contrast. All nuisance training groups are excluded from '
                      'their residuals. Compare constant contrast, domain-specific outcome trees and a full-receipt '
                      'tree with the contrast adjustment. Two whole-booking holdouts with corresponding test fits. '
                      'This is predictive and makes no assumption of a causal spending effect.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
