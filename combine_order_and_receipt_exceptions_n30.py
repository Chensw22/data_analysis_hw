"""Compare two independent reasons to overturn a passenger's receipt-based decision."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import FEES, ROOT, count
from audit_shared_failure_directions_n29 import test_consensus
from group_receipt_posterior_n30 import OUT as PARTY
from joint_split_search_n30 import OUT as SEARCH
from locate_unrecovered_passengers_n30 import inventory
from orthogonal_receipt_contrast_n30 import OUT as CONTRAST
from three_tied_releases_n30 import data
from transfer_exclusive_service_receipts_n30 import OUT as TRANSFER


def merged(ids,fold,tag,y,zero,mixed):
    n=len(y)
    index=pd.Index(ids)
    estimates=np.full((len(ids),9),np.nan)
    for k in range(8):
        with np.load(SEARCH/f'{tag}_{k}.npz') as z:
            q=index.get_indexer(z['ids'])
            assert (q>=0).all()
            np.testing.assert_array_equal(q[q<n],np.flatnonzero(fold==k))
        for folder,domain in [(CONTRAST,zero|mixed),(PARTY,np.ones(len(ids),bool)),(TRANSFER,mixed)]:
            dest=q[domain[q]]
            with np.load(folder/f'{tag}_{k}.npz') as z:
                np.testing.assert_array_equal(z['ids'],ids[dest])
                t=z['train'] if 'train' in z else z['t']
                assert (fold[t]!=k).all()
                np.testing.assert_array_equal(z['labels'],y[t])
                raw=z['scores']
            if folder==CONTRAST:
                estimates[dest,:3]=raw[:,[2,1,4]]
            elif folder==TRANSFER:
                estimates[dest,6:]=raw.mean(1)[:,[2,1,3]]
            else:
                estimates[dest,3:6]=raw.mean(1)[:,[6,5,7]]
    assert np.isfinite(estimates[zero|mixed,:6]).all() and np.isfinite(estimates[mixed]).all()
    return estimates


def decide(values,b,zero,mixed,solo,same):
    contrast,const,rich,peer,traits,sham,source,native,weighted=(values*np.where(b,-1.,1.)[:,None]).T
    z=same&zero&b&~solo
    m=same&mixed&~b
    rules={}
    for key,area,second,ctrl1,ctrl2 in [('zero',z,peer,traits,sham),('mixed',m,source,native,weighted)]:
        # For mixed bills the weighted-source fit is a second transfer estimate.
        # The baseline comparison there uses the native model, not weighted transfer.
        improvement=second-np.maximum(ctrl1,ctrl2) if key=='zero' else np.minimum(second,ctrl2)-ctrl1
        pair=area&(contrast>0)&(second>0)
        rules[key+'_pair']=pair
        rules[key+'_two_increments']=pair&(improvement>0)&(contrast>const)
        rules[key+'_either_increment']=pair&((improvement>0)|(contrast>const))
        rules[key+'_replaces_controls']=pair&(improvement>0)&(rich<=0)
    rules['paired_domains']=rules['zero_pair']|rules['mixed_pair']
    return rules


def run():
    f,y,_,ids,folds,conf,base,masks,solo,same=data()
    n=len(y)
    paid=f[FEES].gt(0).to_numpy()
    zero=(~paid.any(1))&f[FEES].notna().all(axis=1).to_numpy()
    mixed=paid[:,[1,2]].any(1)&paid[:,[0,3,4]].any(1)
    silent,covered=inventory(f,y,ids,folds,conf,base)
    remaining=silent&~covered
    historical=test_consensus(f,y,ids)
    all_flags={};report={}
    for tag,fold in folds.items():
        v=merged(ids,fold,tag,y,zero,mixed)
        simple=decide(v,base[tag],zero,mixed,solo,same[tag])
        core=np.r_[masks[tag]['hard'],historical]
        all_flags[tag]={**simple,**{'historical_'+k:flag&core for k,flag in simple.items()}}
    all_flags['repeat']={k:v&all_flags['ordered'][k]&(base['random']==base['ordered']) for k,v in all_flags['random'].items()}
    for tag,flags in all_flags.items():
        s='random' if tag=='repeat' else tag
        out={}
        for k,flag in flags.items():
            out[k]={zone:count(flag[:n],scope,y!=base[s][:n]) for zone,scope in
                    dict(all=masks[s]['all'],new_orders=masks[s]['new_orders'],remaining=remaining).items()}
            out[k]['test']=int(flag[n:].sum())
        report[tag]=out
        print(tag,[(k,v['all'],v['remaining'],v['test']) for k,v in out.items() if 'increment' not in k],flush=True)
    report['method']=('In zero receipts seek agreement between the residualized receipt contrast and the booking type '
                      'posterior updated by actual peer receipts. In mixed receipts seek agreement with experts trained '
                      'on single-family customers. The optional historical consensus mask is reproducible on test with '
                      'official releases and archived full fits. Each new source has two actual outer training fits for '
                      'each test passenger. The difficult 522 errors and corresponding correct records are descriptive.')
    (ROOT/'reports/nov23_matched_learning_curve/combine_order_and_receipt_exceptions_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
