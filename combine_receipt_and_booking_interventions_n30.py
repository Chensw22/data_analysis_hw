"""Ask if counterfactual receipt and whole-order objections identify different correctable mistakes."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from budget_matched_receipt_replacements_n30 import DONORS
from joint_booking_interactions_n30 import OUT as PARTY
from map_broad_rescue_overlap_n30 import restore
from three_tied_releases_n30 import data


def signals(receipt, dropped, booking, parent):
    sign = np.where(parent, -1., 1.)
    actual, loose, exact = receipt[:,[0,1,5]].T * sign
    full, tail, fixed, adaptive, placebo = dropped[:,:5].T * sign
    _, independent, constant, structured = booking.T * sign
    return {
        'allocation': (actual, actual-np.maximum(loose,exact), (receipt[:,4]>=DONORS)&(receipt[:,8]>=DONORS)),
        'tail': (adaptive, adaptive-np.maximum(full,np.maximum(fixed,placebo)), tail>0),
        'companions': (structured, structured-np.maximum(independent,constant), np.ones(len(parent),bool))}


def combinations(raw, parent, conf, paid, solo):
    out = {}
    vals = signals(*raw,parent)
    for one, two in [('allocation','companions'),('tail','companions'),('allocation','tail')]:
        a, da, support_a = vals[one]
        b, db, support_b = vals[two]
        active = paid & support_a & support_b
        if two == 'companions':
            active &= ~solo
        corroborated = active & (a>0) & (b>0)
        positive = corroborated & (da>0) & (db>0)
        prefix = one+'_'+two+'_'
        out[prefix+'agree'] = corroborated
        out[prefix+'improve_on_controls'] = positive
        out[prefix+'over_margin'] = positive & (da+db>conf)
    return out


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same = data()
    paid = f[FEES].gt(0).any(axis=1).to_numpy()
    n = len(y)
    results={}
    with np.load(PARTY/'aligned.npz') as z:
        for key, v in [('ids',ids),('y',y),('fold',folds['random']),('ordered_fold',folds['ordered'])]:
            np.testing.assert_array_equal(z[key],v)
        blind=z['blind']
        for tag,fold in folds.items():
            first,second=[restore('nov30_'+name,tag,fold,ids,y,paid) for name in
                ['budget_matched_receipt_replacements','suppress_misleading_dominant_charge']]
            raw=[first,second,z[tag]]
            parent=base[tag]
            rows={}
            for name, flag in combinations(raw,parent,conf,paid,solo).items():
                flag &= same[tag]
                row={k:count(flag[:n],scope,parent[:n]!=y) for k,scope in dict(all=masks[tag]['all'],
                    earlier_six_unreached=blind[:n], new_orders=masks[tag]['new_orders'],hard=masks[tag]['hard']).items()}
                row.update(test=int(flag[n:].sum()),earlier_six_test=int((flag&blind)[n:].sum()))
                rows[name]=row
            results[tag]=rows
            print(tag,[(k,v['all'],v['earlier_six_unreached'],v['test']) for k,v in rows.items()],flush=True)
    report=dict(results=results,method='On the three-winner agreement population, pair two of: intact receipt '
        'against matched equal-budget allocations, selective removal of the largest charge against fixed/shuffled/full '
        'controls, and joint booking outcomes against independently estimated or uniformly correlated companions. '
        'For each pair test common opposition, positive increments over both controls, and their sum above the parent '
        'confidence. The repeated-six blind region is the one previously reported, and is not defined by these new scores.')
    (ROOT/'reports/nov23_matched_learning_curve/combined_receipt_and_booking_interventions_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
