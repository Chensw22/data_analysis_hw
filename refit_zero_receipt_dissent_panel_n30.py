"""Deploy the original disagreement filters at the same booking-held training size on every complete zero receipt."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import competing_manifest_triggers_n30 as triggers
import joint_receipt_kernel_density_n30 as receipt
import learn_manifest_age_boundaries_n30 as age_bands
import matched_age_response_surface_n30 as age
import matched_field_decision_fragility_n30 as fields
import receipt_conditioned_manifest_trees_n30 as manifest
import spatial_correlation_of_matched_misses_n30 as spatial
import spending_eligibility_by_life_stage_n30 as stage
from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from audit_shared_failure_directions_n29 import test_consensus
from intersect_manifest_triggers_n30 import prior_votes
from joint_split_search_n30 import OUT as SEARCH
from map_broad_rescue_overlap_n30 import opinion_panels, restore
from matched_receipt_risk_sets_n29 import design as receipt_design
from orthogonal_receipt_contrast_n30 import OUT as ORTH
from paired_view_interactions_n28 import matrices
from replicate_paid_age_stage_corrections_n30 import features as stage_features
from three_tied_releases_n30 import data

OUT=ART/'nov30_zero_receipt_dissent_panel'
REPORT=ROOT/'reports/nov23_matched_learning_curve/refit_zero_receipt_dissent_panel_n30.json'


def run():
    f,y,_,ids,folds,conf,base,masks,solo,same=data()
    n=len(y);g=f.PassengerId.str[:4].to_numpy()
    fees=f[FEES];paid=fees.gt(0).any(axis=1).to_numpy()
    zero=~paid&fees.notna().all(axis=1).to_numpy()
    views=matrices(f);reg,bill,berth,party=views
    spatial_lane,pos=spatial.geometry(f)
    sx=np.c_[reg,bill,pd.get_dummies(pd.Series(spatial_lane),dtype=float),party]
    spatial_full=np.c_[sx,berth]
    dom=receipt_design(f)[2]
    af=age.design(f)[:5]
    ab,sf=stage_features(f,solo)
    rf=np.c_[reg,berth,party]
    receipt_fees=np.log1p(fees.to_numpy())
    mf=manifest.design(f)
    eligible=np.ones(len(ids),bool)
    names,old=opinion_panels(f,y,ids,folds,base,eligible,paid)
    assert names==['age','receipt_density','cross_service','receipt_exchange','spatial','manifest_tree']
    fixed=test_consensus(f,y,ids)
    known_age=f.Age.notna().to_numpy();known_cabin=f.Cabin.notna().to_numpy()
    index=pd.Index(ids)
    OUT.mkdir(exist_ok=True)
    aligned=dict(ids=ids,zero=zero,y=y,old_names=np.asarray(names),
                 new_names=np.asarray(['field_fragility','age_bands','age_service','trigger_both']))
    direct={};report={}
    for j,(tag,fold) in enumerate(folds.items()):
        old_votes=np.zeros((len(ids),6),bool)
        new_votes=np.zeros((len(ids),4),bool)
        p=base[tag]
        old_votes[:n]=old[j][:n]&zero[:n,None]
        orig=restore(triggers.OUT.name,tag,fold,ids,y,eligible)
        new_votes[:n]=(np.column_stack([prior_votes(f,fold,tag,ids,y,p),triggers.decisions(orig,p,conf)['both_directions']])[:n]
                       &zero[:n,None])
        hist=np.r_[masks[tag]['hard'],fixed]&same[tag]
        assigned=np.full(len(ids),-1,int)
        direct[tag]=np.zeros(len(ids),bool)
        for k in range(8):
            t=np.flatnonzero(fold!=k)
            with np.load(SEARCH/f'{tag}_{k}.npz') as z:
                qs=index.get_indexer(z['ids'])
                assert (qs>=0).all()
                np.testing.assert_array_equal(qs[qs<n],np.flatnonzero(fold==k))
                assert (assigned[qs]==-1).all()
                assigned[qs]=k
            with np.load(ORTH/f'{tag}_{k}.npz') as z:
                h=index.get_indexer(z['ids'])
                assert (h>=0).all()
                direct[tag][h]=z['scores'][:,2]<0
            test=qs[(qs>=n)&zero[qs]]
            held=qs[(qs<n)&zero[qs]][:8]
            q=np.r_[held,test]
            assert not np.isin(g[t],g[q]).any()
            path=OUT/f'{tag}_{k}.npz'
            if not path.exists():
                # Age, bill and cabin models reproduce the selected primary output only.
                # Permutations used by their negative controls need not match.
                new=np.column_stack([fields.fit(views,g,y,t,q).mean(1)[:,1],
                                     age_bands.fit(*ab,y,g,t,q)[0].mean(1)[:,3],
                                     stage.fit(*sf,y,g,t,q).mean(1)[:,1,1]])
                trig=triggers.fit(views,y,t,q)
                old_pred=np.column_stack([age.fit(*af,y,g,t,q)[:,1],receipt.fit(rf,receipt_fees,y,g,t,q).mean(1)[:,1],
                                          spatial.scores(sx,spatial_full,g,spatial_lane,pos,dom,y,t,q).mean(1)[:,3],
                                          manifest.fit(*mf,y,g,t,q).mean(1)[:,2]])
                sign=np.where(p[q],-1.,1.)[:,None]
                o=np.zeros((len(q),6),bool)
                o[:,[0,1,4,5]]=(old_pred*sign>0)&np.column_stack([known_age[q],eligible[q],known_cabin[q],eligible[q]])
                a=np.column_stack([(new*sign>0)&np.column_stack([eligible[q],known_age[q],known_age[q]]),
                                   triggers.decisions(trig,p[q],conf[q])['both_directions']])
                np.savez_compressed(path,ids=ids[q],t=t,labels=y[t],old=o,new=a)
            with np.load(path) as z:
                for key,v in [('ids',ids[q]),('t',t),('labels',y[t])]:np.testing.assert_array_equal(z[key],v)
                np.testing.assert_array_equal(z['old'][:len(held)],old_votes[held])
                np.testing.assert_array_equal(z['new'][:len(held)],new_votes[held])
                old_votes[test]=z['old'][len(held):];new_votes[test]=z['new'][len(held):]
            print(tag,k,len(test),flush=True)
        assert (assigned>=0).all()
        direct[tag]&=hist&zero&p
        aligned.update({tag+'_old':old_votes,tag+'_new':new_votes,tag+'_fold':assigned,'historic_'+tag:hist,tag+'_orthogonal':direct[tag]})
    path=OUT/'aligned.npz'
    np.savez_compressed(path,**aligned)
    with np.load(path) as z:
        for key,v in aligned.items():np.testing.assert_array_equal(z[key],v)
    core=aligned['historic_random']&aligned['historic_ordered']&(base['random']==base['ordered'])&zero&base['random']
    quiet=core&~(aligned['random_old']|aligned['ordered_old']).any(1)
    untouched=quiet&~(aligned['random_new']&aligned['ordered_new']).any(1)
    assert (untouched[:n]&(base['random'][:n]!=y)).sum()==242
    for name,mask in dict(all_historical=core,neither_old=quiet,no_repeated_new=untouched,
                          neither_new=quiet&~(aligned['random_new']|aligned['ordered_new']).any(1)).items():
        slots={}
        for tag,gate in dict(**direct,repeat=direct['random']&direct['ordered']).items():
            flag=gate&mask
            w=base['random'][:n]!=y
            slots[tag]=dict(all=count(flag[:n],masks['random']['all'],w),
                            fresh=count(flag[:n],masks['random']['new_orders'],w),
                            test=int(flag[n:].sum()),region_train=int(mask[:n].sum()),region_test=int(mask[n:].sum()))
        report[name]=slots
    print(report,flush=True)
    report['method']=('All complete zero-bill test rows use two genuine 7/8 fits assigned by booking, aligned with '
                      'the joint-split and orthogonal models. Two old paid-only methods abstain. Four old and four '
                      'new active methods are refit; eight in-fold archive sentinel votes per fold are replayed. '
                      'The historical champion consensus uses recorded training replay and fixed published full test '
                      'forecasts. In the no_repeated_new gate a newer source only vetoes if the same source objects '
                      'in both protocols. Local populations were discovered on these labels.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
