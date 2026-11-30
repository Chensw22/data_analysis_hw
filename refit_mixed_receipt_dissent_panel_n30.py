"""Reproduce the 199- and 178-miss populations on every mixed-receipt test passenger."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import matched_receipt_context_swaps_n30 as exchange
import refit_zero_receipt_dissent_panel_n30 as panel
import transport_between_dominant_services_n30 as cross
from age_hazard_evidence_n29 import ART, FEES, ROOT
from audit_remaining_mixed_receipt_votes_n30 import populations
from audit_shared_failure_directions_n29 import test_consensus
from combine_order_and_receipt_exceptions_n30 import merged
from distinguish_two_receipt_exceptions_n30 import OUT as MATCH
from four_tied_releases_n30 import data
from intersect_manifest_triggers_n30 import prior_votes
from joint_split_search_n30 import OUT as SEARCH
from map_broad_rescue_overlap_n30 import opinion_panels, restore
from shared_receipt_intensity_n30 import OUT as INTENSITY

OUT=ART/'nov30_mixed_receipt_dissent_panel'
REPORT=ROOT/'reports/nov23_matched_learning_curve/refit_mixed_receipt_dissent_panel_n30.json'


def paid_models(inputs,g,y,t,held,test):
    cx,swap=inputs
    q=np.r_[held,test]
    a=cross.fit(*cx,y,t,q)[:,2]
    # Reuse the original holdout's cell order, which determines the random reference
    # sample within each cell. Cells seen only on test are evaluated separately.
    context,bills,cell,_=swap
    new=~np.isin(cell[test],cell[held])
    normal=np.r_[held,test[~new]]
    b=np.empty(len(q))
    score=exchange.fit(context,bills,cell,g,y,t,normal)[:,2]
    b[:len(held)]=score[:len(held)]
    b[len(held)+np.flatnonzero(~new)]=score[len(held):]
    if new.any():
        b[len(held)+np.flatnonzero(new)]=exchange.fit(context,bills,cell,g,y,t,test[new])[:,2]
    return np.column_stack([a,b])


def final_five(ids,n,fold,tag,y,zero,mixed,solo):
    orig=merged(ids,fold,tag,y,zero,mixed)
    output=np.zeros((len(ids),5),bool)
    output[:,0]=orig[:,0]>0;output[:,1]=(orig[:,3]>0)&~solo;output[:,2]=orig[:,6]>0
    index=pd.Index(ids)
    for k in range(8):
        with np.load(SEARCH/f'{tag}_{k}.npz') as z:q=index.get_indexer(z['ids'])
        for folder,name,dest,col in [(MATCH,f'{tag}_{k}_mixed.npz',q[mixed[q]],3),
                                     (INTENSITY,f'{tag}_{k}.npz',q,4)]:
            t=np.flatnonzero((fold!=k)&(mixed[:n] if col==3 else True))
            with np.load(folder/name) as z:
                np.testing.assert_array_equal(z['ids'],ids[dest])
                np.testing.assert_array_equal(z['t'],t)
                np.testing.assert_array_equal(z['labels'] if 'labels' in z else z['y'],y[t])
                scores=z['scores'] if 'scores' in z else z['raw']
                output[dest,col]=scores[:,:,2].mean(1)>0
    return output


def run():
    f,y,_,ids,folds,conf,base,masks,solo,same=data()
    n=len(y);g=f.PassengerId.str[:4].to_numpy();index=pd.Index(ids)
    fees=f[FEES];positive=fees.gt(0).to_numpy();paid=positive.any(1)
    mixed=positive[:,[1,2]].any(1)&positive[:,[0,3,4]].any(1)
    zero=~paid&fees.notna().all(axis=1).to_numpy()
    views=panel.matrices(f);reg,bill,berth,party=views
    lane,pos=panel.spatial.geometry(f)
    spatial=np.c_[reg,bill,pd.get_dummies(pd.Series(lane),dtype=float),party]
    dom=panel.receipt_design(f)[2]
    af=panel.age.design(f)[:5];ab,sf=panel.stage_features(f,solo)
    rf=np.c_[reg,berth,party];receipt_fees=np.log1p(fees.to_numpy())
    mf=panel.manifest.design(f);ep=(cross.design(f),exchange.design(f))
    known_age=f.Age.notna().to_numpy();known_cabin=f.Cabin.notna().to_numpy()
    everyone=np.ones(len(ids),bool)
    names,old=opinion_panels(f,y,ids,folds,base,everyone,paid)
    official=test_consensus(f,y,ids)
    original199,original_repeated=populations(f,y,ids,folds,conf,base,solo,same)
    aligned=dict(ids=ids,y=y,mixed=mixed,old_names=np.array(names),
                 new_names=np.array(['field_fragility','age_bands','age_service','trigger_both']),
                 later_names=np.array(['receipt_contrast','peer_receipt','single_service_transfer','matched_exception','ordinal_receipt']))
    OUT.mkdir(exist_ok=True)
    checks={}
    for j,(tag,fold) in enumerate(folds.items()):
        p=base[tag]
        old_votes=np.zeros((len(ids),6),bool);old_votes[:n]=old[j][:n]&mixed[:n,None]
        new_votes=np.zeros((len(ids),4),bool)
        trig=restore(panel.triggers.OUT.name,tag,fold,ids,y,everyone)
        new_votes[:n]=np.column_stack([prior_votes(f,fold,tag,ids,y,p),panel.triggers.decisions(trig,p,conf)['both_directions']])[:n]&mixed[:n,None]
        assigned=np.full(len(ids),-1,int);sentinels=0;paid_checks=0
        for k in range(8):
            t=np.flatnonzero(fold!=k);tp=t[paid[t]]
            with np.load(SEARCH/f'{tag}_{k}.npz') as z:qs=index.get_indexer(z['ids'])
            assert (qs>=0).all() and np.all(assigned[qs]==-1)
            np.testing.assert_array_equal(qs[qs<n],np.flatnonzero(fold==k))
            assigned[qs]=k
            test=qs[(qs>=n)&mixed[qs]]
            held=qs[(qs<n)&mixed[qs]][:12];hp=qs[(qs<n)&paid[qs]]
            q=np.r_[held,test]
            assert not np.isin(g[t],g[q]).any()
            path=OUT/f'{tag}_{k}.npz'
            if not path.exists():
                z=paid_models(ep,g,y,tp,hp,test)
                paid_sign=np.where(p[hp],-1.,1.)[:,None]*z[:len(hp)]>0
                np.testing.assert_array_equal(paid_sign,old[j][hp,2:4])
                new=np.column_stack([panel.fields.fit(views,g,y,t,q).mean(1)[:,1],
                                     panel.age_bands.fit(*ab,y,g,t,q)[0].mean(1)[:,3],
                                     panel.stage.fit(*sf,y,g,t,q).mean(1)[:,1,1]])
                trig=panel.triggers.fit(views,y,t,q)
                common=np.column_stack([panel.age.fit(*af,y,g,t,q)[:,1],
                          panel.receipt.fit(rf,receipt_fees,y,g,t,q).mean(1)[:,1],
                          panel.spatial.scores(spatial,np.c_[spatial,berth],g,lane,pos,dom,y,t,q).mean(1)[:,3],
                          panel.manifest.fit(*mf,y,g,t,q).mean(1)[:,2]])
                sign=np.where(p[q],-1.,1.)[:,None]
                earlier=np.zeros((len(q),6),bool)
                earlier[:,[0,1,4,5]]=(common*sign>0)&np.column_stack([known_age[q],everyone[q],known_cabin[q],everyone[q]])
                earlier[:,2:4]=np.vstack([z[np.searchsorted(hp,held)],z[len(hp):]])*sign>0
                added=np.column_stack([(new*sign>0)&np.column_stack([everyone[q],known_age[q],known_age[q]]),
                    panel.triggers.decisions(trig,p[q],conf[q])['both_directions']])
                np.savez_compressed(path,ids=ids[q],t=t,labels=y[t],old=earlier,new=added,
                                    paid_ids=ids[hp],paid_sign=paid_sign)
            with np.load(path) as z:
                for key,v in [('ids',ids[q]),('t',t),('labels',y[t]),('paid_ids',ids[hp])]:np.testing.assert_array_equal(z[key],v)
                np.testing.assert_array_equal(z['paid_sign'],old[j][hp,2:4])
                np.testing.assert_array_equal(z['old'][:len(held)],old_votes[held])
                np.testing.assert_array_equal(z['new'][:len(held)],new_votes[held])
                old_votes[test]=z['old'][len(held):];new_votes[test]=z['new'][len(held):]
            sentinels+=len(held);paid_checks+=len(hp)
            print(tag,k,len(test),flush=True)
        assert (assigned>=0).all()
        checks[tag]=dict(held_passengers_all_models=sentinels,held_paid_passengers_two_extra_models=paid_checks,
                         mixed_test_rows=int(mixed[n:].sum()))
        hist=np.r_[masks[tag]['hard'],official]&same[tag]
        aligned.update({tag+'_old':old_votes,tag+'_new':new_votes,tag+'_fold':assigned,
                        tag+'_later':final_five(ids,n,fold,tag,y,zero,mixed,solo)&mixed[:,None],
                        'historic_'+tag:hist})
    scope=aligned['historic_random']&aligned['historic_ordered']&mixed&~base['random']&~base['ordered']
    scope&=~(aligned['random_old']|aligned['ordered_old']).any(1)
    scope&=~(aligned['random_new']&aligned['ordered_new']).any(1)
    repeated=aligned['random_later']&aligned['ordered_later']
    uncovered=scope&~repeated.any(1)
    np.testing.assert_array_equal(scope[:n],original199)
    np.testing.assert_array_equal(repeated[:n][mixed[:n]],original_repeated[mixed[:n]])
    assert (scope[:n]&y).sum()==199 and (uncovered[:n]&y).sum()==178
    aligned.update(scope199=scope,scope178=uncovered)
    path=OUT/'aligned.npz'
    np.savez_compressed(path,**aligned)
    with np.load(path) as z:
        for key,v in aligned.items():np.testing.assert_array_equal(z[key],v)
    report=dict(checks=checks,scopes={k:dict(train=int(mask[:n].sum()),errors=int((mask[:n]&y).sum()),
                     test=int(mask[n:].sum())) for k,mask in [('scope199',scope),('scope178',uncovered)]},
                method='Apply the four historical releases and original historical consensus, then veto any '
                'objection from the original six in either allocation, any same-method repeated objection from '
                'the subsequent four, and finally any repeated objection from the five latest techniques. '
                'Every mixed test passenger receives calibrated 7/8-size held-booking predictions from each active '
                'model for both protocols. For the two paid-only models replay all held paid passengers; for all '
                'ten reconstructed models replay twelve mixed passengers per fold. Latest five already have '
                'aligned real test-fold caches. Training scopes are compared elementwise to the previous audit.')
    print(report,flush=True)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
