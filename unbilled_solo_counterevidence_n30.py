"""Audit two previously uncombined signals for solo passengers with no positive service charge."""
import json

import numpy as np
from scipy.special import logit

from age_hazard_evidence_n29 import ART, FEES, ROOT
from audit_shared_failure_directions_n29 import test_consensus
from three_tied_releases_n30 import data
from view_margin_arbitration_n29 import gather

REPORT=ROOT/'reports/nov23_matched_learning_curve/unbilled_solo_counterevidence_n30.json'


def aligned(path, ids, y):
    with np.load(ART/path/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        np.testing.assert_array_equal(z['y'],y)
        return {k:z[k] for k in z.files}


def run():
    frame,y,g,ids,folds,confidence,base,masks,solo,same=data()
    n=len(y)
    groups=frame.PassengerId.str[:4].to_numpy()
    population=solo & ~frame[FEES].gt(0).any(axis=1).to_numpy()
    trip=aligned('corroborated_foundation_review_n30',ids,y)
    side=aligned('nov29_adjusted_cabin_side_contrasts',ids,y)
    neighbors=aligned('nov29_neighboring_cabin_manifest',ids,y)
    past=test_consensus(frame,y,ids)
    rows={};edits={}
    for tag,fold in folds.items():
        np.testing.assert_array_equal(trip[tag+'_fold'],fold)
        np.testing.assert_array_equal(side[tag+'_fold'],fold)
        parent=base[tag]
        sign=np.where(parent,-1.,1.)
        raw=gather(ids,y,groups,tag,fold)
        # Pure registration model: origin, declared sleep, destination, VIP and age.
        registration=logit(raw[:,:,0].clip(.006,.994))*sign[:,None]
        # Positive means the actual destination provides evidence against the current class.
        observed_route,permuted_route=(trip[tag+'_route']*sign[:,None]).T
        observed=frame.Destination.notna().to_numpy()
        personal=(registration>0).all(1)&observed
        # Both arms are different external bookings on this deck. The independent neighbor model
        # only reads unlabeled features around the cabin, including the opposite lane.
        own,real,sham=(neighbors[tag]*sign[:,None]).T
        local=real>0
        supported=side[tag+'_details'][:,0,1].astype(bool)
        sr=logit(side[tag].clip(.003,.997))*sign[:,None]
        matched=(sr[:,3]>0)&supported
        flags={'registry_control':personal,
               'itinerary_against_shuffle':personal&(observed_route>0)&(observed_route>permuted_route),
               'local_neighbors_control':local,
               'matched_sides_control':matched,
               'neighbor_and_matched_side':local&matched&(real>sham)&(sr[:,3]>sr[:,6])}
        rows[tag]={}
        ss=population & same[tag]
        cohort=masks[tag]['all']&ss[:n]
        wrong=parent[:n]!=y
        rows[tag]['population']=dict(all=int(cohort.sum()),errors=int((cohort&wrong).sum()),test=int(ss[n:].sum()))
        for key,act in flags.items():
            decision=act&ss
            edits.setdefault(key,[]).append(decision)
            def count(m):
                return [int((decision[:n]&m&wrong).sum()),int((decision[:n]&m&~wrong).sum())]
            rows[tag][key]=dict(all=count(masks[tag]['all']),new_orders=count(masks[tag]['new_orders']),
                earlier_consensus=count(masks[tag]['hard']),test=int(decision[n:].sum()),
                test_earlier_consensus=int((decision[n:]&past).sum()))
    common=masks['random']['all']&masks['ordered']['all']&(base['random'][:n]==base['ordered'][:n])
    wrong=base['random'][:n]!=y
    persistent={}
    for key,(a,b) in edits.items():
        shared=a&b
        np.testing.assert_array_equal(a[n:],b[n:])
        def counts(m):
            return [int((shared[:n]&m&wrong).sum()),int((shared[:n]&m&~wrong).sum())]
        persistent[key]=dict(all=counts(common),new_orders=counts(common&masks['random']['new_orders']),
            earlier_consensus=counts(common&masks['random']['hard']&masks['ordered']['hard']),test=int(shared[n:].sum()))
    report=dict(primary=['itinerary_against_shuffle','neighbor_and_matched_side'],
                source_exclusion='None of the four source folders was used by archived_nonzero_mechanisms_review_n30. No threshold was selected from this review.',
                method='The first rule requires all three refits of the registration-only model to oppose the incumbent, and the observed destination to favor that outcome more than a shuffled destination. The second requires the model of nearby cabin manifests and the model matching port and starboard passengers to agree; both real scores must beat their own shuffled controls. Only single-passenger bookings without a positive service charge for which all three 82.534% submissions agree are changed.',
                counts='[fixed,harmed]. Each model refits on random and contiguous whole-booking splits; the same passengers contribute to both. Full-data test scores are identical across splits. The 3, 9 and 27 berth spacing experiment was not reused.',
                by_split=rows,repeated=persistent)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':
    run()
