"""Rebuild paired decisions from the archived cabin fits and audit coverage of persistent common errors."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from cabin_basket_champion_n29 import source
from export_solo_and_group_cabin_evidence_n30 import NAME, SOLO, PARTY, replay
from generalize_neighbor_side_evidence_n30 import flag as geography
from joint_booking_interactions_n30 import OUT as BOOKING
from remaining_shared_misses_after_panels_n29 import repeated_objections
from routed_unbilled_solo_cabins_n30 import OUT as FITS, SEED, decision
from three_tied_releases_n30 import data
from unbilled_solo_counterevidence_n30 import aligned
from verify_unbilled_cabin_and_party_scope_n30 import choices


def edits(f,y,ids,folds,base,solo,same):
    n=len(y);zeros=~f[FEES].gt(0).any(axis=1).to_numpy()
    sides=aligned('nov29_adjusted_cabin_side_contrasts',ids,y)
    near=aligned('nov29_neighboring_cabin_manifest',ids,y)
    votes=[]
    common=solo & zeros & same['random'] & same['ordered'] & (base['random']==base['ordered'])
    for tag in folds:
        np.testing.assert_array_equal(sides[tag+'_fold'],folds[tag])
        signals=np.c_[sides[tag][:,3],sides[tag][:,6],near[tag][:,1:3],sides[tag+'_details'][:,0,1]]
        votes.append(decision(signals,base['random'],common)[:n])
    last=np.zeros(n,bool)
    seen=np.zeros(n,bool)
    for k in range(8):
        with np.load(FITS/f'{SEED}_{k}.npz') as z:
            take=z['q']<n;q=z['q'][take]
            assert not np.isin(z['t'],q).any() and not seen[q].any()
            np.testing.assert_array_equal(z['ids'][take],ids[q])
            np.testing.assert_array_equal(z['labels'],y[z['t']])
            last[q]=decision(z['signals'][take],base['random'][q],common[q])
            seen[q]=True
    assert seen[common[:n]].all()
    votes.append(last)
    minimum=json.loads((ART/SOLO/'selection.json').read_text())['minimum']
    solo_edit=np.sum(votes,axis=0)>=minimum
    method=json.loads((ART/PARTY/'selection.json').read_text())['chosen']
    official=source(NAME,f.iloc[n:])[1]
    with np.load(ART/NAME/'inputs.npz') as z:
        np.testing.assert_array_equal(z['solo_ids'],ids[n:])
        np.testing.assert_array_equal(replay(z)>=.5,official)
    result={}
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        for tag,p in base.items():
            geo=geography(near[tag],sides[tag],sides[tag+'_details'],p)
            party=choices(geo,z[tag],p,solo,zeros&same[tag])[method]
            result[tag]=np.r_[solo_edit | (party[:n]&~solo[:n]),p[n:]!=official]
    return result


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same=data();n=len(y)
    flags=edits(f,y,ids,folds,base,solo,same)
    core,_=repeated_objections(f,y,ids,folds,conf,base,masks,solo,same)
    paired=json.loads((ART/NAME/'selection.json').read_text())['paired']
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);blind=z['blind']
    result={}
    for tag,flag in flags.items():
        wrong=base[tag][:n]!=y
        row={k:count(flag[:n],m,wrong) for k,m in dict(all=masks[tag]['all'],earlier_common=core,
            six_unreached=blind[:n],new_orders=masks[tag]['new_orders']).items()}
        assert row['all']==paired[tag]['combined'] and flag[n:].sum()==6
        result[tag]=row
    output=dict(paired=result,test_still_unreached=int((flags['random']&blind)[n:].sum()))
    print(output,flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/replay_combined_cabin_evidence_n30.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
