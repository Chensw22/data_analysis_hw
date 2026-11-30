"""Locate the remaining consensus errors by predicted direction and visible service use."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import FEES, ROOT
from competing_manifest_triggers_n30 import OUT as TRIGGERS, decisions
from intersect_manifest_triggers_n30 import prior_votes
from joint_booking_interactions_n30 import OUT as BOOKING
from map_broad_rescue_overlap_n30 import opinion_panels, restore
from three_tied_releases_n30 import data


def inventory(frame,y,ids,folds,conf,base):
    n=len(y)
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        blind=z['blind']
    bills=frame[FEES]
    paid=bills.gt(0).any(axis=1).to_numpy()
    _,olds=opinion_panels(frame,y,ids,folds,base,blind,paid)
    silent=blind[:n]&~olds[0][:n].any(1)&~olds[1][:n].any(1)
    votes=[]
    for tag,fold in folds.items():
        p=base[tag]
        raw=restore(TRIGGERS.name,tag,fold,ids,y,np.ones(len(ids),bool))
        votes.append(np.column_stack([prior_votes(frame,fold,tag,ids,y,p),
                                      decisions(raw,p,conf)['both_directions']])[:n])
    recovered=(votes[0]&votes[1]).any(1)
    return silent,recovered


def run():
    frame,y,_,ids,folds,conf,base,_,solo,_=data()
    n=len(y)
    silent,recovered=inventory(frame,y,ids,folds,conf,base)
    bills=frame[FEES]
    paid=bills.gt(0).any(axis=1).to_numpy()
    reference=base['random'][:n]
    np.testing.assert_array_equal(reference[silent],base['ordered'][:n][silent])
    wrong=reference!=y
    def row(zone):
        region=silent&zone
        errors=wrong&region
        kept=region&~recovered
        return dict(people=int(region.sum()),errors=int(errors.sum()),
                    fixed=int((errors&recovered).sum()),harmed=int((region&~wrong&recovered).sum()),
                    still_wrong=int((kept&wrong).sum()),remaining_otherwise_correct=int((kept&~wrong).sum()),
                    solo_still_wrong=int((kept&wrong&solo[:n]).sum()))
    full=row(np.ones(n,bool))
    assert (full['people'],full['errors'],full['fixed'],full['harmed'])==(5768,554,32,312)
    # Missing fees are visible as unknown. Keep zero-looking incomplete receipts distinct from observed zeros.
    positive=bills.gt(0).iloc[:n].to_numpy()
    retail=positive[:,[1,2]].any(1)
    personal=positive[:,[0,3,4]].any(1)
    complete=bills.iloc[:n].notna().all(axis=1).to_numpy()
    receipt={'complete_no_positive':~paid[:n]&complete,'incomplete_no_positive':~paid[:n]&~complete,
             'retail_only':retail&~personal,'personal_only':personal&~retail,'both':retail&personal}
    assert np.equal(np.stack(list(receipt.values())).sum(0),1).all()
    table={k:{str(b):row(mask&(reference==b)) for b in (False,True)} for k,mask in receipt.items()}
    assert all(sum(cell[k] for values in table.values() for cell in values.values())==v for k,v in full.items())
    report=dict(definition='Passenger-level descriptive inventory, conditional on zero objections from the historical six '
                 'in either grouped evaluation. A rescue requires the same newer method to object in both. Split remaining '
                 'passengers by recorded positive services and the submitted parent direction. Each passenger enters one cell. '
                 'FoodCourt and ShoppingMall form retail; RoomService, Spa and VRDeck form personal. The first four direct '
                 'objections are measured here; this is not an exhaustive oracle over all trained models.',all=full,by_receipt_and_original_class=table)
    (ROOT/'reports/nov23_matched_learning_curve/locate_unrecovered_passengers_n30.json').write_text(json.dumps(report,indent=2)+'\n')
    for key,values in table.items():
        print(key,{k:(v['still_wrong'],v['remaining_otherwise_correct']) for k,v in values.items()},flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
