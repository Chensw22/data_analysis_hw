"""Check which categorical failure-pattern assumptions reproduce corrections within the old consensus."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ROOT,count
from audit_shared_failure_directions_n29 import test_consensus
from complementary_error_coverage_n29 import load
from tied_cabin_age_releases_n29 import data


def decisions(raw,old,b,conf):
    sign=np.where(b,-1.,1.)[:,None]
    pair=raw[:,:,0]*sign
    full=raw[:,:,1]*sign
    latent=old[:,:,1]*sign
    plain=old[:,:,0]*sign
    pair_delta=(pair-latent).mean(1)>conf
    full_delta=(full-latent).mean(1)>conf
    agreement=(pair.mean(1)>0)&(full.mean(1)>0)
    confirmed=agreement&pair_delta&full_delta
    return dict(confirmed=confirmed,new_over_latent=confirmed&(latent.mean(1)<=0),
                latent_also_opposes=confirmed&(latent.mean(1)>0),
                both_above_independent=confirmed&((pair-plain).mean(1)>conf)&((full-plain).mean(1)>conf),
                positive=confirmed&~b,negative=confirmed&b)


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same=data()
    n=len(y)
    test=test_consensus(f,y,ids)
    report={}
    for tag in folds:
        a=load('conditional_error_pattern_likelihood',tag,ids,y)
        old=load('shared_view_failure_state',tag,ids,y)
        core=np.r_[masks[tag]['hard']&same[tag][:n],test]
        b=base[tag]
        rows={}
        for key,fl in decisions(a,old,b,conf).items():
            sel=fl&core
            row={s:count(sel[:n],m,b[:n]!=y) for s,m in masks[tag].items()}
            row['test']=int(sel[n:].sum())
            rows[key]=row
        report[tag]=rows
        print(tag,[(s,v['all'],v['test']) for s,v in rows.items()],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/compare_failure_assumptions.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
