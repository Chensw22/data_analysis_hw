"""Identify exceptions within the highest-risk unresolved orders using separately trained weighted models."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count
from blind_neural_kernel_benchmark_d01 import allocation
from compare_new_error_coverage_d01 import OUT as COVERAGE
from five_scored_releases_d01 import load
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices

OUT=ART/'dec01_learn_exceptions_in_high_risk_orders'
REPORT=ROOT/'reports/nov23_matched_learning_curve/learn_exceptions_in_high_risk_orders_d01.json'


def main():
    ids,y,b,known,later,five,hard=load()
    n=len(y)
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(f.PassengerId,ids)
    with np.load(COVERAGE/'aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        remaining=hard&~a['stable'].any(1)
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        margin=a['conf']
    threshold=np.quantile(margin[n:][remaining[n:]],.1)
    high=remaining & (margin<=threshold)
    near=(margin<=2*threshold)
    x=np.c_[np.column_stack(matrices(f)),margin,b]
    g=f.PassengerId.str[:4].to_numpy()
    e=y!=b[:n]
    early=known&~later
    # Predict the target population membership in raw feature space; use its
    # posterior odds for covariance reweighting, independent of the outcome.
    outputs=[]
    for tag in ('62533','81349','contiguous'):
        if tag=='contiguous':
            order,inv=np.unique(g,return_inverse=True)
            fold=np.minimum(4,5*inv//len(order))
        else:
            fold=allocation(g,'dec01-targeted-'+tag,5)
        preds=np.zeros((len(ids),4),bool)
        for k in range(5):
            train=np.flatnonzero((fold[:n]!=k)&early)
            q=np.flatnonzero((fold==k)&high)
            assert not np.isin(g[train],g[q]).any()
            classifier=LogisticRegression(C=.1,max_iter=350).fit(x[train],high[train])
            odds=np.clip(np.exp(classifier.decision_function(x[train])),.01,3)
            weights=[np.ones(len(train)),odds,np.where(near[train],1,.05),np.where(high[train],1,.05)]
            for m,w in enumerate(weights):
                # Keep effective total mass comparable as the training measure changes.
                fit=boost().fit(x[train],e[train],sample_weight=w/w.mean())
                preds[q,m]=fit.predict_proba(x[q])[:,1]>.5
        outputs.append(preds)
    raw=np.stack(outputs)
    methods={tag:dict(global_fit=v[:,0],density_weighted=v[:,1],near_only=v[:,2],target_weighted=v[:,3],
                      all_adapted=v[:,1:].all(1),adapted_only=(~v[:,0])&(v[:,1:].sum(1)>=2))
             for tag,v in zip(('random_one','random_two','contiguous'),raw)}
    per=list(methods.values())
    methods['repeat']={k:np.stack([a[k] for a in per]).sum(0)>=2 for k in per[0]}
    def stats(v):
        return dict(all=count(v[:n],known,e),early=count(v[:n],early,e),later=count(v[:n],later,e),test=int(v[n:].sum()))
    result={tag:{k:stats(v) for k,v in bank.items()} for tag,bank in methods.items()}
    result.update(high_risk=stats(high),threshold=float(threshold),method='Focus on the lowest tenth of test proxy '
                  'margin in the currently unresolved population. Compare global risk versus target-domain odds, '
                  'wider margin neighbourhood and target-membership weighting. All fitting excludes the query '
                  'booking and the entire later set. The frozen challenging population was identified retrospectively.')
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,reference=b,risk_scope=high,votes=raw)
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    print(result['high_risk'],result['repeat'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
