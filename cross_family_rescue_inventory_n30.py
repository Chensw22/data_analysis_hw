"""Distinguish shared mistakes that nobody challenges from cases challenged by different models across refits."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import FEES, ROOT, count
from joint_booking_interactions_n30 import OUT as BOOKING
from map_broad_rescue_overlap_n30 import opinion_panels, restore
from three_tied_releases_n30 import data


def run():
    f,y,g,ids,folds,_,base,masks,solo,same=data();n=len(y)
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);blind=z['blind']
    paid=f[FEES].gt(0).any(axis=1).to_numpy()
    names,opinions=opinion_panels(f,y,ids,folds,base,blind,paid)
    left,right=[a[:n] for a in opinions]
    assert not (left & right).any()
    r,s=left.any(1),right.any(1)
    populations={'neither':~r&~s,'one_split_only':r^s,'both_different_sources':r&s}
    assert np.all(np.stack(list(populations.values())).sum(0)==1)
    wrong=base['random'][:n]!=y
    assert (blind[:n]&wrong).sum()==659
    added=[]
    for tag,fold in folds.items():
        new=[]
        for folder in ['matched_field_decision_fragility','learn_manifest_age_boundaries','spending_eligibility_by_life_stage']:
            z=restore('nov30_'+folder,tag,fold,ids,y,np.ones(len(ids),bool)).mean(1)
            observed=np.ones(len(ids),bool) if 'fragility' in folder else f.Age.notna().to_numpy()
            outcome=z[:,1] if 'fragility' in folder else (z[:,3] if 'boundaries' in folder else z[:,1,1])
            new.append(observed[:n] & (outcome[:n]*np.where(base[tag][:n],-1.,1.)>0))
        added.append(np.column_stack(new))
    same_new=added[0]&added[1]
    report={}
    for key,pop in populations.items():
        zone=blind[:n]&pop
        by_mode={name:count(same_new[:,i],zone,wrong) for i,name in enumerate(['field_changes','age_bands','age_service_pattern'])}
        report[key]=dict(people=int(zone.sum()),baseline_errors=int((zone&wrong).sum()),
            baseline_correct=int((zone&~wrong).sum()),solo_errors=int((zone&wrong&solo[:n]).sum()),
            new_models=by_mode,new_union=count(same_new.any(1),zone,wrong))
    detail={}
    for i,a in enumerate(names):
        for j,b in enumerate(names[i+1:],i+1):
            pair=(left[:,i]&right[:,j])|(left[:,j]&right[:,i])
            detail[a+'+'+b]=count(pair,blind[:n],wrong)
    report['cross_pairs']=detail
    report['definition']='The original six-method blind set requires no individual method to oppose the incumbent in both protocols. Split its 659 mistakes and all corresponding originally correct passengers by whether any method opposed in neither, one, or both protocols. In the last category the sources necessarily differ. New union requires one of three newer methods to object in both. Pair counts can overlap; main categories cannot. No test-row labels or inferred test membership for these two-fit states.'
    print({k:v for k,v in report.items() if k in populations},flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/cross_family_rescue_inventory_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
