"""Combine incremental age evidence with alternative estimates of incremental spending dependence."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count
from complementary_error_coverage_n29 import load
from corroborate_spending_exception_models_n30 import read
from remaining_shared_misses_after_panels_n29 import repeated_objections
from tied_cabin_age_releases_n29 import data


def evidence(raw_age,kernel,peak,identity,b):
    sign=np.where(b,-1.,1.)
    prior,age,space,sham=(raw_age*sign[:,None]).T
    ind,k=(kernel.mean(1)*sign[:,None]).T
    p,i1,j1,i2,j2=(peak*sign[:,None]).T
    blind,direct,indep,rank=(identity*sign[:,None]).T
    budget=np.c_[k,p+(j1+j2)/2,rank]
    dx=np.c_[k-ind,(j1+j2-i1-i2)/2,rank-indep]
    return np.c_[age,space],np.c_[age-prior,space-sham],budget,dx


def rules(raw,conf):
    age,ag,receipt,move=raw
    # Use one vote per related receipt family, independent of the separate age vote.
    au=(age>0).all(1)
    delta=ag.mean(1)
    enough=(receipt>0).sum(1)>=2
    joint=au&enough
    bill=np.median(move,axis=1)
    return dict(validated=joint,agree_with_increments=joint&(delta>0)&(bill>0),
                combined_margin=joint&(delta>0)&(bill>0)&(delta+bill>conf),
                each_clears_margin=joint&(delta>conf)&(bill>conf),
                age_changes_receipt=au&(delta>conf)&enough,
                receipt_changes_age=au&enough&(bill>conf),
                distinct_sources=(age[:,0]>0)&(ag[:,0]>0)&(receipt[:,0]>0)&(move[:,0]>0)&(ag[:,0]+move[:,0]>conf))


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same=data()
    n=len(y)
    core,votes=repeated_objections(f,y,ids,folds,conf,base,masks,solo,same)
    quiet=core&~votes.any(1)
    all_rows=np.ones(len(f),bool)
    report={}
    for tag,fold in folds.items():
        age=read(tag,fold,ids,'nov30_matched_age_response_surface','scores',all_rows)
        kernel=read(tag,fold,ids,'nov30_joint_receipt_kernel_density','scores',all_rows)
        peak=load('maximum_charge_likelihood',tag,ids,y)
        identity=load('ranked_service_identity',tag,ids,y)
        b=base[tag]
        val=evidence(age,kernel,peak,identity,b)
        rows={}
        for name,select in rules(val,conf).items():
            flag=select&same[tag]&f.Age.notna().to_numpy()
            row={s:count(flag[:n],m,b[:n]!=y) for s,m in dict(masks[tag],persistent=quiet).items()}
            row['test']=int(flag[n:].sum());rows[name]=row
        report[tag]=rows
        print(tag,[(k,v['all'],v['hard'],v['test']) for k,v in rows.items()],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/join_age_and_receipt_evidence_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
