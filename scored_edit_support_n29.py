"""Audit recurring validation edits and representation of each scored change set using only aggregate public scores."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, FEES, data as first_data
from coupled_service_champion_n29 import data as current_data
from coupled_service_families_n29 import policies as coupled
from passenger_companion_charge_dependence_n29 import OUT as PEER
from verify_origin_companion_spending_n29 import actions
from verify_paying_service_partitions_n29 import edits

NAMES=['proposal_n29_coupled_service_families','proposal_n29_paying_service_partitions','proposal_n29_origin_companion_spending']


def run():
    frame,y,g,ids,_,conf,first,masks,solo=first_data()
    _,yy,_,ii,_,_,now,_,_=current_data()
    np.testing.assert_array_equal(yy,y)
    np.testing.assert_array_equal(ii,ids)
    n=len(y)
    paid=frame[FEES].gt(0).any(axis=1).to_numpy()
    booking=frame.PassengerId.str[:4]
    size=booking.map(booking.value_counts()).clip(upper=3).to_numpy()-1
    masks_by_release={}
    for tag in first:
        with np.load(ART/'nov29_coupled_service_families/aligned.npz') as c,np.load(ART/'nov29_all_service_partition_dependence/aligned.npz') as p,np.load(ART/'nov29_registry_charge_state_dependence/aligned.npz') as r,np.load(PEER/'aligned.npz') as h:
            for z in [c,p,r,h]:
                np.testing.assert_array_equal(z['ids'],ids)
                np.testing.assert_array_equal(z['y'],y)
            origin,peer=actions(r[tag][:,0,:],h[tag],~solo,now[tag],conf)
            masks_by_release[tag]=[coupled(c[tag],first[tag],conf)['prior_confirmed'],edits(p[tag],now[tag],conf,paid),origin|peer]
    report={}
    for j,name in enumerate(NAMES):
        ref=first if j==0 else now
        receipt=json.loads((ROOT/'reports'/name/'followup_result.json').read_text())
        csv=pd.read_csv(ART/name/'submission.csv')
        np.testing.assert_array_equal(csv.PassengerId,ids[n:])
        rows={}
        sets={}
        for tag in ref:
            b=ref[tag]
            fl=masks_by_release[tag][j]
            np.testing.assert_array_equal(b[n:]^fl[n:],csv.Transported)
            src=masks[tag]['all']&fl[:n]
            # Match direction, presence of reported spending, and order size.
            cell=(b.astype(int)*2+paid)*3+size
            hits=b[:n]!=y
            cats=12
            tested=np.bincount(cell[n:][fl[n:]],minlength=cats)
            labeled=np.bincount(cell[:n][src],minlength=cats)
            fixed=np.bincount(cell[:n][src&hits],minlength=cats)
            covered=labeled>0
            estimate=np.divide(fixed,labeled,out=np.zeros(cats),where=covered)
            rows[tag]=dict(fixed=int(np.sum(src&hits)),harmed=int(np.sum(src&~hits)),changed_test=int(tested.sum()),
                 test_in_cells_without_validation_edits=int(tested[~covered].sum()),
                 test_in_cells_with_at_most_two_validation_edits=int(tested[labeled<=2].sum()),
                 estimated_net_on_supported_test_cells=float(np.sum(tested[covered]*(2*estimate[covered]-1))))
            sets[tag]=src
        r,o=sets.values()
        same_base=ref['random'][:n]==ref['ordered'][:n]
        matched=r&o&same_base
        rows['repeat']=dict(changed_in_both=int(matched.sum()),fixed_in_both=int((matched&(ref['random'][:n]!=y)).sum()),
               harmed_in_both=int((matched&(ref['random'][:n]==y)).sum()),changed_in_either=int((r|o).sum()))
        rows['public']=dict(parent=receipt['first_score'],candidate=receipt['score'],delta_pp=round(100*(receipt['score']-receipt['first_score']),4))
        report[name]=rows
        print(name,rows,flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/scored_edit_support.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
