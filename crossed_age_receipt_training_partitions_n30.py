"""Test age and receipt evidence from different held-booking fits on rows untouched by the scored diagonal pairing."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count
from audit_shared_failure_directions_n29 import test_consensus
from remaining_shared_misses_after_panels_n29 import repeated_objections
from route_consensus_age_receipt_n30 import NAME as THIRD,SEEDS
from three_tied_releases_n30 import data
from verify_consensus_age_receipt_n30 import edit


def predictions(ids,y,folds,eligible):
    n=len(y);bank_age=[];bank_bill=[]
    with np.load(ART/THIRD/'inputs.npz') as packet:
        np.testing.assert_array_equal(packet['ids'],ids[n:])
        test_age,test_bill=packet['age'],packet['receipt']
    for j,tag in enumerate([*folds,*map(str,SEEDS)]):
        a=np.zeros((len(ids),4));r=np.zeros((len(ids),2,2));seen=np.zeros(n,bool)
        for k in range(8):
            if tag in folds:
                h=np.flatnonzero(folds[tag]==k);t=np.flatnonzero(folds[tag]!=k)
                for folder,target in [('matched_age_response_surface',a),('joint_receipt_kernel_density',r)]:
                    with np.load(ART/('nov30_'+folder)/f'{tag}_{k}.npz') as z:
                        for key,val in [('ids',ids[h]),('t',t),('labels',y[t])]:np.testing.assert_array_equal(z[key],val)
                        target[h]=z['scores']
            else:
                with np.load(ART/'nov30_consensus_age_receipt_replication'/f'{tag}_{k}.npz') as z:
                    h=pd.Index(ids[:n]).get_indexer(z['ids']);assert (h>=0).all()
                    np.testing.assert_array_equal(z['labels'],y[z['t']]);assert not np.isin(h,z['t']).any()
                    a[h],r[h]=z['a'],z['r']
            assert not seen[h].any();seen[h]=True
        assert seen[eligible[:n]].all()
        a[n:],r[n:]=test_age[j],test_bill[j]
        bank_age.append(a);bank_bill.append(r)
    return np.stack(bank_age),np.stack(bank_bill)


def rules(age,bill,b,conf,eligible):
    matrix=np.array([[edit(a,r,b,conf,eligible) for r in bill] for a in age])
    diag=matrix[np.arange(len(age)),np.arange(len(age))]
    assert not diag.any()
    count_pairs=matrix.sum((0,1))
    age_support=matrix.any(1).sum(0);bill_support=matrix.any(0).sum(0)
    # Use the same per-source effect and direction conditions as the scored parent.
    avg=edit(age.mean(0),bill.mean(0),b,conf,eligible)
    return dict(any=count_pairs>0,two_pairs=count_pairs>=2,
                both_supported=(age_support>=2)&(bill_support>=2),mean=avg,
                independent_of_one_fit=(age_support>=2)&(bill_support>=2)&(count_pairs>=3))


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same=data();n=len(y);b=base['random']
    core,old=repeated_objections(f,y,ids,folds,conf,base,masks,solo,same)
    eligible=np.r_[core,test_consensus(f,y,ids)&same['random'][n:]]&f.Age.notna().to_numpy()
    a,r=predictions(ids,y,folds,eligible)
    rows={}
    for name,flag in rules(a,r,b,conf,eligible).items():
        row={s:count(flag[:n],m,b[:n]!=y) for s,m in dict(masks['random'],persistent=core&~old.any(1)).items()}
        row['test']=int(flag[n:].sum());row['distinct_validation_orders']=int(len(np.unique(g[flag[:n]])))
        rows[name]=row
    print([(k,v['all'],v['persistent'],v['test']) for k,v in rows.items()],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/crossed_age_receipt_training_partitions_n30.json').write_text(json.dumps(dict(
        results=rows,method='Test all sixteen pairings of four age fits and four receipt fits. Each held passenger and whole booking were excluded from every fit predicting them. The four paired diagonal votes reproduce the previous public candidate, and none may trigger in this three-winner-agreement population. The training sets overlap; votes count as support patterns, not independent people.'),indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
