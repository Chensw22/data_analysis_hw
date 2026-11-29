"""Test signed shared-view objections on the actual consensus of all historical and current releases."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, FEES, count, inputs, tied_six, NAME as FIRST
from cabin_basket_champion_n29 import NAME as CABIN,source
from coupled_service_champion_n29 import NAME as SPENDING
from tied_cabin_age_releases_n29 import NAME as AGE,data
from complementary_error_coverage_n29 import load


def test_consensus(frame,y,ids):
    _,yy,_,fold,ii,_,_,seven,versions=inputs()
    np.testing.assert_array_equal(yy,y)
    np.testing.assert_array_equal(ii,ids)
    six=tied_six(versions,seven,ids,y,fold)
    n=len(y)
    releases=np.column_stack([source(name,frame.iloc[n:])[1] for name in [FIRST,SPENDING,CABIN,AGE]])
    all_votes=np.column_stack([six['random'][n:],seven[n:]>=.5,releases])
    return (all_votes==all_votes[:,-1,None]).all(1)


def run():
    f,y,g,ids,folds,conf,base,masks,solo,agreed=data()
    n=len(y)
    actual=test_consensus(f,y,ids)
    paid=f[FEES].gt(0).any(axis=1).to_numpy()
    report={}
    for tag in folds:
        b=base[tag]
        core=np.r_[masks[tag]['hard']&agreed[tag][:n],actual]
        raw=load('shared_view_failure_state',tag,ids,y)
        signed=raw*np.where(b,-1.,1.)[:,None,None]
        ind,joint,sham,stack=(signed[:,:,j] for j in range(4))
        mean=joint.mean(1)>0
        repeated=(joint>0).all(1)
        rules=dict(mean=mean,stable=repeated,over_independent=mean&(ind.mean(1)<=0),
                   over_stack=mean&(stack.mean(1)<=0),joint_and_stack=mean&(stack.mean(1)>0),
                   above_shuffled=mean&(joint.mean(1)>sham.mean(1)))
        rows={}
        for key,mask in rules.items():
            row={}
            for s,stratum in dict(all=np.ones(len(f),bool),to_transported=~b,to_not_transported=b,
                                   paying=paid,no_positive=~paid,solo=solo,multi=~solo).items():
                flag=core&mask&stratum
                row[s]=dict(**count(flag[:n],masks[tag]['all'],b[:n]!=y),test=int(flag[n:].sum()))
            rows[key]=row
        report[tag]=rows
        print(tag,[(k,v['all'],v['to_transported'],v['to_not_transported']) for k,v in rows.items()],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/shared_failure_directions.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
