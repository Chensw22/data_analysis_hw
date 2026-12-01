"""Replicate two fixed feature ablations in independent booking fits and a second boosting architecture."""
import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from decompose_manifest_view_errors_d01 import OUT as PRIMARY
from five_scored_releases_d01 import load
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices

OUT=ART/'dec01_replicate_shared_error_view_drops'
REPORT=ROOT/'reports/nov23_matched_learning_curve/replicate_shared_error_view_drops_d01.json'


def changes(predictions,parent,unbilled,mixed):
    full,without_registration,without_party=predictions.T>=0
    return (full==parent)&((unbilled&(without_registration!=parent))|(mixed&(without_party!=parent)))


def main():
    ids,y,b,known,later,same,hard=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId.to_numpy(str),ids)
    group=frame.PassengerId.str[:4].to_numpy()
    cost=frame[FEES].gt(0).to_numpy()
    unbilled=hard&b&~cost.any(1)
    mixed=hard&~b&cost[:,[1,2]].any(1)&cost[:,[0,3,4]].any(1)
    views=matrices(frame)
    x=[np.column_stack(v) for v in (views,views[1:],views[:3])]
    with np.load(PRIMARY/'aligned.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        original=changes(a['scores'][:,[15,14,7]],b,unbilled,mixed)
    tags=('dec01-repeat-88147','contiguous')
    all_scores=[]
    for tag in tags:
        if tag=='contiguous':
            # Form five continuous windows among the full manifest's booking IDs.
            # All members of an order, including test passengers, use one window.
            order,inv=np.unique(group,return_inverse=True)
            fold=np.minimum(4,5*inv//len(order))
        else:
            fold=allocation(group,tag,5)
        scores=np.full((2,len(ids),3),np.nan)
        for k in range(5):
            train=np.flatnonzero(fold[:n]!=k)
            q=np.flatnonzero(fold==k)
            assert not np.isin(group[train],group[q]).any()
            for c,design in enumerate(x):
                first=boost().fit(design[train],y[train])
                scores[0,q,c]=first.predict(design[q],raw_score=True)
                second=CatBoostClassifier(iterations=320,depth=6,learning_rate=.065,l2_leaf_reg=5,
                     allow_writing_files=False,verbose=False,thread_count=2,random_seed=3181+k)
                second.fit(design[train],y[train])
                scores[1,q,c]=second.predict(design[q],prediction_type='RawFormulaVal')
        assert np.isfinite(scores).all()
        all_scores.append(scores)
        print(tag,flush=True)
    all_scores=np.stack(all_scores)
    ballot=np.stack([[changes(s,b,unbilled,mixed) for s in v] for v in all_scores])
    supported=ballot.all(1)
    tests=dict(original=original,rand_light=ballot[0,0],rand_cat=ballot[0,1],ordered_light=ballot[1,0],
               ordered_cat=ballot[1,1],cross_arch_any=supported.any(0),cross_arch_both=supported.all(0),
               original_and_cross_arch_any=original&supported.any(0),original_and_cross_arch_both=original&supported.all(0))
    def measure(v,m):
        flag=v&m
        return dict(all=count(flag[:n],known,y!=b[:n]),later=count(flag[:n],later,y!=b[:n]),test=int(flag[n:].sum()))
    result={name:{r:measure(v,m) for r,m in dict(all=hard,unbilled=unbilled,mixed=mixed).items()} for name,v in tests.items()}
    result['method']='Two hypotheses chosen from the original block ablation: remove registration for zero-spend '
    result['method']+='positive consensus, remove booking context for mixed-spend negative consensus. Refit full and '
    result['method']+='ablated LightGBM and CatBoost in entirely new random and contiguous whole-order partitions. '
    result['method']+='Both architectures must change direction in the same fit to earn a joint vote. Same labels reused.'
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,reference=b,scores=all_scores,ballots=ballot,original=original,
                        unbilled=unbilled,mixed=mixed)
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    print({k:v['all'] for k,v in result.items() if k!='method'},flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
