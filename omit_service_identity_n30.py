"""Check whether an outcome predicted from a receipt's sorted amounts survives removing item identity."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import FEES, ROOT, count
from audit_remaining_mixed_receipt_votes_n30 import populations
from four_tied_releases_n30 import data
from service_subset_substitution_n30 import OUT


def run():
    f,y,_,ids,folds,confidence,base,masks,solo,same=data()
    n=len(y);index=pd.Index(ids)
    positive=f[FEES].gt(0).to_numpy()
    mixed=positive[:,[1,2]].any(1)&positive[:,[0,3,4]].any(1)
    scope,votes=populations(f,y,ids,folds,confidence,base,solo,same)
    remaining=scope&~votes.any(1)
    flags={};report={}
    for tag,fold in folds.items():
        raw=np.full((len(ids),4),np.nan)
        for k in range(8):
            t=np.flatnonzero((fold!=k)&mixed[:n])
            with np.load(OUT/f'{tag}_{k}.npz') as z:
                np.testing.assert_array_equal(z['t'],t)
                np.testing.assert_array_equal(z['y'],y[t])
                q=index.get_indexer(z['ids'])
                assert (q>=0).all()
                np.testing.assert_array_equal(q[q<n],np.flatnonzero((fold==k)&mixed[:n]))
                raw[q]=z['scores']
        assert np.isfinite(raw[mixed]).all()
        hidden=raw[:,0]
        restored=raw[:,1:]
        eligible=(~base[tag])&same[tag]&mixed
        use_hidden=(hidden>0)&eligible
        rich=restored.max(1)
        flags[tag]=dict(hidden=use_hidden,all_restore_revert=use_hidden&(rich<=0),
                        hardest_reversion=use_hidden&(rich<=0)&(hidden-rich>confidence),
                        substitution_reverts=use_hidden&(restored[:,2]<=0),
                        substantial_penalty=use_hidden&(hidden-rich>confidence))
    flags['repeat']={k:flag&flags['ordered'][k] for k,flag in flags['random'].items()}
    for tag,bucket in flags.items():
        ref='random' if tag=='repeat' else tag
        rows={k:dict(all=count(flag[:n],masks[ref]['all'],y),
                     fresh=count(flag[:n],masks[ref]['new_orders'],y),scope199=count(flag[:n],scope,y),
                     remaining178=count(flag[:n],remaining,y),test=int(flag[n:].sum())) for k,flag in bucket.items()}
        report[tag]=rows
        print(tag,[(k,v['all'],v['remaining178'],v['test']) for k,v in rows.items()],flush=True)
    report['method']=('Compare transport predictions from the within-family sorted-amount model before adding specific '
                      'chosen items with three set likelihood models that restore item identities. Consider only mixed '
                      'receipts and negative predictions agreed on by four scored models. Eligibility uses no query label. '
                      'This exploratory analysis followed the initial comparison and reuses its held bookings and scores.')
    (ROOT/'reports/nov23_matched_learning_curve/omit_service_identity_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
