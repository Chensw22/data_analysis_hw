"""Check transfer of the paired cabin signal from unbilled solo bookings to the rest of the manifest."""
import json

import numpy as np
from scipy.special import logit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import FEES, ART, ROOT, count
from joint_booking_interactions_n30 import OUT as BOOKING
from three_tied_releases_n30 import data
from unbilled_solo_counterevidence_n30 import aligned


def flag(neighbors,side,details,parent):
    sign=np.where(parent,-1.,1.)[:,None]
    _,real,sham=(neighbors*sign).T
    matched=logit(side.clip(.003,.997))*sign
    return (real>0)&(matched[:,3]>0)&details[:,0,1].astype(bool)&(real>sham)&(matched[:,3]>matched[:,6])


def run():
    f,y,g,ids,folds,_,base,masks,solo,same=data()
    n=len(y)
    a=aligned('nov29_adjusted_cabin_side_contrasts',ids,y)
    b=aligned('nov29_neighboring_cabin_manifest',ids,y)
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);blind=z['blind']
    paid=f[FEES].gt(0).any(axis=1).to_numpy()
    regions={'all':np.ones(len(ids),bool),'unbilled_solo':~paid&solo,'unbilled_multi':~paid&~solo,
             'paid_solo':paid&solo,'paid_multi':paid&~solo}
    source=json.loads((ROOT/'reports/nov23_matched_learning_curve/unbilled_solo_counterevidence_n30.json').read_text())
    report={};all_edits={}
    for tag,fold in folds.items():
        np.testing.assert_array_equal(a[tag+'_fold'],fold)
        ref=base[tag];wrong=ref[:n]!=y
        change=flag(b[tag],a[tag],a[tag+'_details'],ref)&same[tag]
        all_edits[tag]=change
        rows={}
        for key,region in regions.items():
            pick=change&region
            rows[key]=dict(all=count(pick[:n],masks[tag]['all'],wrong),six_unreached=count(pick[:n],blind[:n],wrong),
                new_orders=count(pick[:n],masks[tag]['new_orders'],wrong),test=int(pick[n:].sum()))
        original=source['by_split'][tag]['neighbor_and_matched_side']
        assert list(rows['unbilled_solo']['all'].values())==original['all']
        assert rows['unbilled_solo']['test']==original['test']
        report[tag]=rows
        print(tag,[(k,v['all'],v['test']) for k,v in rows.items()],flush=True)
    both=all_edits['random']&all_edits['ordered']
    known=masks['random']['all']&(base['random'][:n]==base['ordered'][:n])
    report['repeat']={k:count((both&m)[:n],known,base['random'][:n]!=y) for k,m in regions.items()}
    report['scope']='Identical conjunction of both existing spatial signals, evaluated on the four disjoint booking-size/payment populations. Both use the same held labels. Tests use the two full-data fits, which are identical across protocols.'
    (ROOT/'reports/nov23_matched_learning_curve/generalize_neighbor_side_evidence_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
