"""Compare new conditional receipt, high-specificity, and matched comparison predictions on actual parent decisions."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count
from audit_shared_failure_directions_n29 import test_consensus
from matched_receipt_risk_sets_n29 import design
from remaining_shared_misses_after_panels_n29 import repeated_objections,restore
from tied_cabin_age_releases_n29 import data


def read(tag,fold,ids,folder,key,domain):
    n=len(fold)
    if folder.startswith('nov30_'):
        pieces=[]
        for k in range(8):
            q=np.flatnonzero(fold==k)
            with np.load(ART/folder/f'{tag}_{k}.npz') as z:
                np.testing.assert_array_equal(z['ids'],ids[q])
                pieces.append((q,z[key]))
        out=np.zeros((len(ids),*pieces[0][1].shape[1:]))
        for q,values in pieces:out[q]=values
    else:
        val=restore(folder,tag,fold,ids,key,domain)
        out=np.zeros((len(ids),*val.shape[1:]))
        out[:n]=val
        folder='nov29_'+folder
    with np.load(ART/folder/'test.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids[n:][domain[n:]])
        out[n+np.flatnonzero(domain[n:])]=z[key]
    return out


def flags(raw,b,dom,conf):
    full,matched,rank=raw
    toward=np.where(b,-1.,1.)[:,None]
    event_sign=toward*np.where(dom==0,-1.,1.)[:,None]
    candidates=[full[:,:,1]*toward,matched[:,:,1]*event_sign,rank[:,:,1]*event_sign]
    controls=[full[:,:,0]*toward,matched[:,:,0]*event_sign,rank[:,:,0]*event_sign]
    direct=np.column_stack([s.mean(1)>0 for s in candidates])
    strong=np.column_stack([(s>0).all(1) for s in candidates])
    gains=np.column_stack([(s-z).mean(1)>conf for s,z in zip(candidates,controls)])
    return dict(any=direct.any(1),majority=direct.sum(1)>=2,consensus=direct.all(1),
                three_replicated=strong.all(1),two_replicated=strong.sum(1)>=2,
                two_plus_increments=(strong.sum(1)>=2)&((gains&strong).sum(1)>=2),
                consensus_increment=direct.all(1)&(strong&gains).any(1),
                matched_and_receipts=strong[:,0]&strong[:,1],
                receipts_and_tail=strong[:,0]&strong[:,2],matched_and_tail=strong[:,1]&strong[:,2])


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same=data()
    _,_,dom,_,_=design(f);eligible=dom!=1
    n=len(y)
    core,votes=repeated_objections(f,y,ids,folds,conf,base,masks,solo,same)
    quiet=core&~votes.any(1)
    th=test_consensus(f,y,ids)
    report={}
    for tag,fold in folds.items():
        raw=[read(tag,fold,ids,name,key,scope) for name,key,scope in [
            ('nov30_joint_receipt_kernel_density','scores',np.ones(len(ids),bool)),
            ('matched_receipt_risk_sets','score',eligible),('high_specificity_spending_ranking','scores',eligible)]]
        rows={}
        for name,change in flags(raw,base[tag],dom,conf).items():
            rows[name]={}
            for where,domain in dict(eligible=eligible,zero=dom==0,personal=dom==2).items():
                flag=change&domain&same[tag]
                row={s:count(flag[:n],m,base[tag][:n]!=y) for s,m in dict(masks[tag],persistent=quiet).items()}
                row['test']=int(flag[n:].sum());row['test_consensus']=int((th&flag[n:]).sum())
                rows[name][where]=row
        report[tag]=rows
        print(tag,[(k,v['eligible']['all'],v['eligible']['persistent'],v['eligible']['test']) for k,v in rows.items()],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/corroborate_spending_exception_models_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
