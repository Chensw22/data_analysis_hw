"""Test geography on all unbilled bookings; use the whole-booking model to corroborate changes on multi-person orders."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from cabin_basket_champion_n29 import NAME as PARENT, source
from generalize_neighbor_side_evidence_n30 import flag as geography
from joint_booking_interactions_n30 import OUT as BOOKING
from three_tied_releases_n30 import data
from unbilled_solo_counterevidence_n30 import aligned
from verify_zero_receipt_density_n29 import sha256, validate_submission, write

NAME='proposal_n30_unbilled_cabin_and_booking'


def choices(geo, booking, parent, solo, eligible):
    _,ind,fixed,joint=booking.T*np.where(parent,-1.,1.)
    all_geo=geo & eligible
    return dict(all_unbilled=all_geo, party_support=all_geo & (solo | (joint>0)),
        favorable_interaction=all_geo & (solo | ((joint>ind)&(joint>fixed))),
        confirmed_interaction=all_geo & (solo | ((joint>0)&(joint>ind)&(joint>fixed))))


def replay(z):
    p=z['parent'];hard=p>=.5
    geo=geography(z['neighbors'],z['side'],z['details'],hard)
    edits=choices(geo,z['booking'],hard,z['solo'],z['eligible'])[str(z['chosen'])]
    return np.where(edits,np.where(p==.5,np.nextafter(.5,0),1-p),p)


def run():
    f,y,g,ids,folds,_,base,masks,solo,same=data();n=len(y)
    zero=~f[FEES].gt(0).any(axis=1).to_numpy()
    sides=aligned('nov29_adjusted_cabin_side_contrasts',ids,y)
    neighbors=aligned('nov29_neighboring_cabin_manifest',ids,y)
    report={};test_flags=None
    with np.load(BOOKING/'aligned.npz') as joint:
        for key,v in [('ids',ids),('y',y),('fold',folds['random']),('ordered_fold',folds['ordered'])]:
            np.testing.assert_array_equal(joint[key],v)
        for tag,fold in folds.items():
            np.testing.assert_array_equal(sides[tag+'_fold'],fold)
            p=base[tag]
            eligible=zero & same[tag]
            geo=geography(neighbors[tag],sides[tag],sides[tag+'_details'],p)
            flags=choices(geo,joint[tag],p,solo,eligible)
            rows={}
            for key,change in flags.items():
                row={s:count(change[:n],m,p[:n]!=y) for s,m in dict(all=masks[tag]['all'],
                    multi=masks[tag]['all']&~solo[:n],solo=masks[tag]['all']&solo[:n],
                    blind=joint['blind'][:n],new_orders=masks[tag]['new_orders']).items()}
                row.update(test=int(change[n:].sum()),test_multi=int((change[n:] & ~solo[n:]).sum()))
                rows[key]=row
            if test_flags is None:test_flags={k:v[n:].copy() for k,v in flags.items()}
            else:
                for key,v in flags.items():np.testing.assert_array_equal(v[n:],test_flags[key])
            report[tag]=rows
            print(tag,[(k,v['all'],v['multi'],v['test']) for k,v in rows.items()],flush=True)
        valid=[]
        def gain(group):return group['fixed']-group['harmed']
        for key in test_flags:
            rows=[report[tag][key] for tag in folds]
            # Additional scope must contribute on multi-person bookings in both
            # development protocols. A solo-only result cannot qualify an extension.
            if min(gain(r['all']) for r in rows)>0 and min(gain(r['multi']) for r in rows)>=0 and sum(gain(r['multi']) for r in rows)>0 and rows[0]['test_multi']>0:
                valid.append((min(gain(r['multi']) for r in rows),sum(gain(r['multi']) for r in rows),key))
        summary=dict(paired=report,method='On all unbilled bookings where the three incumbents agree, check whether '
            'adding support from the joint booking outcome model lets the earlier solo geography rule extend to multi-person '
            'orders. Show the additional stratum independently. Source probabilities, passenger labels and folds are reused.',
            passing=[k for _,_,k in valid])
        write(ROOT/'reports/nov23_matched_learning_curve/unbilled_cabin_and_party_scope_n30.json',summary)
        if not valid:return
        name=max(valid)[-1]
        p,hard,digest=source(PARENT,f.iloc[n:])
        packet=dict(parent=p,ids=ids[n:],neighbors=neighbors['random'][n:],side=sides['random'][n:],
                    details=sides['random_details'][n:],booking=joint['random'][n:],solo=solo[n:],
                    eligible=zero[n:]&same['random'][n:],chosen=name)
    out=ART/NAME;out.mkdir(exist_ok=True);model=out/'inputs.npz'
    np.savez_compressed(model,**packet)
    pred=replay(packet)
    with np.load(model) as z:again=replay(z)
    np.testing.assert_array_equal(pred,again)
    np.testing.assert_array_equal((pred>=.5)!=hard,test_flags[name])
    csv=out/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=pred>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=pred,reload_probability=again)).to_csv(out/'test_probabilities.csv',index=False)
    check=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert not any(json.loads(r.read_text()).get('file_sha256')==check['sha256'] for r in (ROOT/'reports').glob('*/online_attempts/*.json'))
    version=NAME.removeprefix('proposal_')
    for dest in [out,ROOT/'reports'/NAME]:
        write(dest/'manifest.json',dict(**check,version=version,parents={PARENT:digest},training_rows=n,model_sha256=sha256(model),changed=int(test_flags[name].sum()),reload_difference=0))
        write(dest/'selection.json',dict(version=version,chosen=name,**summary))


if __name__=='__main__':
    with threadpool_limits(1):
        run()
