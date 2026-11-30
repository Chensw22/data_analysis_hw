"""Replay the fourth official 82.534% release and expose the agreement region of all four scored models."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from audit_shared_failure_directions_n29 import test_consensus
from cabin_basket_champion_n29 import source
from corroborate_untouched_zero_orders_n30 import evaluate
from export_destination_and_zero_errors_n30 import NAME, replay, route_votes
from locate_unrecovered_passengers_n30 import inventory
from receipt_conditioned_destination_n30 import OUT
from three_tied_releases_n30 import data as previous


def aligned():
    f,y,g,ids,folds,conf,base,masks,solo,same=previous()
    n=len(y);b=base['random']
    receipt=json.loads((ROOT/'reports'/NAME/'followup_result.json').read_text())
    assert receipt['ref']=='59138979' and receipt['score']==.82534
    _,official,digest=source(NAME,f.iloc[n:])
    assert digest=='9dea01d8405bcdd1c7cff7aa316362687f40fe5d38ee2010e9db917f200b5e51'
    idx=pd.Index(ids)
    raw=np.full((3,len(ids)),np.nan)
    for j,tag in enumerate(['random','ordered','replicate']):
        for k in range(8):
            with np.load(OUT/f'{tag}_{k}.npz') as z:
                q=idx.get_indexer(z['ids']);t=z['t']
                assert (q>=0).all() and np.isnan(raw[j,q]).all()
                np.testing.assert_array_equal(z['labels'],y[t])
                raw[j,q]=z['scores'][:,2]
    assert np.isfinite(raw).all()
    scope=np.r_[masks['random']['hard']&masks['ordered']['hard'],test_consensus(f,y,ids)]
    scope&=same['random']&same['ordered']&(b==base['ordered'])&f.Destination.notna().to_numpy()
    zero,_,_=evaluate(f,y,ids,folds,conf,base,masks,solo,same)
    changed=(route_votes(raw,b,conf,scope).sum(0)>=2)|zero
    with np.load(ART/NAME/'inputs.npz') as packet:
        for key,v in [('ids',ids[n:]),('route',raw[:,n:]),('eligible',scope[n:])]:
            np.testing.assert_array_equal(packet[key],v)
        np.testing.assert_array_equal(official,replay(packet)>=.5)
    expected=json.loads((ROOT/'reports'/NAME/'selection.json').read_text())['results']['combined']
    assert count(changed[:n],masks['random']['all'],y!=b[:n])==expected['all']
    assert changed[n:].sum()==expected['test']==12
    matched={}
    for tag,v in same.items():
        np.testing.assert_array_equal(base[tag][n:]^changed[n:],official)
        assert not (changed&~v).any()
        matched[tag]=v&~changed
    return (f,y,g,ids,folds,conf,base,masks,solo,matched),changed


def data():
    return aligned()[0]


def run():
    (f,y,g,ids,folds,conf,base,masks,solo,same),changed=aligned()
    n=len(y);b=base['random']
    silent,covered=inventory(f,y,ids,folds,conf,base)
    remaining=silent&~covered
    wrong=b[:n]!=y
    assert count(changed[:n],remaining,wrong)=={'fixed':10,'harmed':3}
    keep=same['random'][:n]&same['ordered'][:n]
    paid=f[FEES].gt(0).to_numpy()
    mixed=paid[:,[1,2]].any(1)&paid[:,[0,3,4]].any(1)
    zero=f[FEES].eq(0).all(axis=1).to_numpy()
    categories=dict(complete_zero=zero,mixed=mixed,other=~zero&~mixed)
    assert np.stack(list(categories.values())).sum(0).min()==1
    report=dict(public_reference='59138979',score=.82534,test_agree_all_four=int(same['random'][n:].sum()),
        changes_against_first=int(changed[n:].sum()),test_to_transported=int((changed[n:]&~b[n:]).sum()),
        test_solo=int((changed[n:]&solo[n:]).sum()),previously_unrecovered=int((remaining&wrong).sum()),
        previously_unrecovered_and_four_way_agree=int((remaining&wrong&keep).sum()),by_receipt={})
    for key,m in categories.items():
        report['by_receipt'][key]=dict(test_changed=int((m[n:]&changed[n:]).sum()),
            known=count(changed[:n],m[:n]&masks['random']['all'],wrong),
            previously_unrecovered_and_controls=count(changed[:n],m[:n]&remaining,wrong))
    assert report['test_agree_all_four']==4251 and sum(r['test_changed'] for r in report['by_receipt'].values())==12
    print(report,flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/four_tied_releases_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
