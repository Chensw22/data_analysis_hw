"""Combine only the change attributable to each of three new manifest mechanisms."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from booking_mark_recurrence_n30 import fit as recurrence_fit, recurrence, terms
from competing_manifest_triggers_n30 import fit as trigger_fit
from joint_booking_interactions_n30 import OUT as BOOKING
from joint_split_search_n30 import OUT as SEARCH
from map_broad_rescue_overlap_n30 import opinion_panels
from paired_view_interactions_n28 import matrices
from three_tied_releases_n30 import data

OUT = ART/'nov30_reconcile_three_manifest_changes'
REPORT = ROOT/'reports/nov23_matched_learning_curve/reconcile_three_manifest_changes_n30.json'


def changes(raw, parent, conf):
    sign = np.where(parent, -1., 1.)[:,None]
    prior, greedy, joint, additive, trigger, block, plain, recurrence, sham1, sham2 = (raw*sign).T
    effects = np.column_stack([joint-greedy, np.minimum(trigger,block)-additive,
                               recurrence-np.maximum(sham1,sham2)])
    end = np.column_stack([joint, np.minimum(trigger,block), recurrence])
    confirmed = (effects>0) & (end>0)
    return dict(median_effect=np.median(effects,axis=1)>conf,
                confirmed_median=(np.median(effects,axis=1)>conf)&(confirmed.sum(1)>=2),
                all_strengthen=(effects.min(1)>0)&(confirmed.sum(1)>=2),
                both_field_models=confirmed[:,0]&confirmed[:,1],
                both_order_models=confirmed[:,0]&confirmed[:,2],
                trigger_with_order=confirmed[:,1]&confirmed[:,2],
                three_agree=confirmed.all(1))


def main():
    f,y,_,ids,folds,conf,parent,masks,_,same=data()
    n=len(y)
    group=f.PassengerId.str[:4].to_numpy()
    views=matrices(f)
    manifest=np.column_stack(views)
    mapped=pd.Index(ids)
    assert mapped.is_unique
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        blind=z['blind']
    _,panel=opinion_panels(f,y,ids,folds,parent,blind,f[FEES].gt(0).any(axis=1).to_numpy())
    silent=blind[:n]&~panel[0][:n].any(1)&~panel[1][:n].any(1)
    OUT.mkdir(exist_ok=True)
    features=None
    report={};flags={}
    for tag,fold in folds.items():
        scores=np.full((len(ids),10),np.nan)
        for k in range(8):
            train=np.flatnonzero(fold!=k)
            held=np.flatnonzero(fold==k)
            with np.load(SEARCH/f'{tag}_{k}.npz') as z:
                query=mapped.get_indexer(z['ids'])
                np.testing.assert_array_equal(query[query<n],held)
                np.testing.assert_array_equal(z['train'],train)
                assert (query>=0).all() and not np.isin(group[query],group[train]).any()
                scores[query,:3]=z['odds']
            for folder,where in [('nov30_competing_manifest_triggers',slice(3,6)),('nov30_booking_mark_recurrence',slice(6,10))]:
                with np.load(ART/folder/f'{tag}_{k}.npz') as z:
                    for key,v in [('ids',ids[held]),('t',train),('labels',y[train])]:np.testing.assert_array_equal(z[key],v)
                    v=z['scores']
                    scores[held,where]=v if v.ndim==2 else v.mean(1)
            # Refit on the exact held-booking training sets used above. This allows
            # a real two-fit agreement rule on unlabeled test passengers.
            test=query[query>=n]
            checkpoint=OUT/f'{tag}_{k}.npz'
            if not checkpoint.exists():
                if features is None:
                    features=[terms(recurrence(f,s),f) for s in (None,38101,38102)]
                verify=np.r_[held[:4],test]
                trig=trigger_fit(views,y,train,verify)
                marks=recurrence_fit(manifest,features,y,group,train,verify).mean(1)
                both=np.column_stack([trig,marks])
                np.testing.assert_allclose(both[:4],scores[held[:4],3:],atol=1.e-7)
                np.savez_compressed(checkpoint,ids=ids[test],t=train,labels=y[train],scores=both[4:])
            with np.load(checkpoint) as z:
                for key,v in [('ids',ids[test]),('t',train),('labels',y[train])]:np.testing.assert_array_equal(z[key],v)
                scores[test,3:]=z['scores']
        assert np.isfinite(scores).all()
        rules=changes(scores,parent[tag],conf)
        flags[tag]={key:flag&same[tag] for key,flag in rules.items()}
    same_parent=parent['random']==parent['ordered']
    flags['repeat']={key:item&flags['ordered'][key]&same_parent for key,item in flags['random'].items()}
    for tag,plans in flags.items():
        source='random' if tag=='repeat' else tag
        scopes=dict(all=masks[source]['all'],new_orders=masks[source]['new_orders'],blind=blind[:n],silent=silent)
        wrong=parent[source][:n]!=y
        choices={}
        for name,flag in plans.items():
            choices[name]={s:count(flag[:n],mask,wrong) for s,mask in scopes.items()}
            choices[name]['test']=int(flag[n:].sum())
        report[tag]=choices
        print(tag,[(k,v['all'],v['silent'],v['test']) for k,v in choices.items()],flush=True)
    report['method']=('Orient each effect against the submitted parent. Compare joint split search to greedy, '
                      'the weaker of two outcome-trigger estimates to additive logistic regression, and actual order '
                      'recurrence to the stronger of two locally permuted booking controls. Use fixed median and sign '
                      'agreement rules without fitting weights on these outcomes. Every test booking receives two distinct '
                      'training fits aligned to the local evaluations. The repeat rule requires same person, direction and rule.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        main()
