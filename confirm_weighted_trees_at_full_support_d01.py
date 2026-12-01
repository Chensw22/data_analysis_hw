"""Require repeated out-of-fold changes and a near-full refit before recommending a weighted tree."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count
from blind_neural_kernel_benchmark_d01 import allocation
from five_scored_releases_d01 import load
from locate_unresolved_after_pair_training_d01 import OUT as HISTORY
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from replicate_hard_weighting_d01 import OUT as PAIRED, TAGS, NEW

OUT = ART/'dec01_full_support_weighted_trees'
REPORT = ROOT/'reports/nov23_matched_learning_curve/confirm_weighted_trees_at_full_support_d01.json'


def refit(x,group,y,t,q,inner):
    probabil = np.full(len(t),np.nan)
    assert not np.isin(group[t],group[q]).any()
    for i in range(4):
        mask = inner[t]==i
        s = t[~mask]
        probabil[mask] = boost().fit(x[s],y[s]).predict_proba(x[t[mask]])[:,1]
    correct = np.where(y[t],probabil,1-probabil).clip(.001,.999)
    weights = 1+3*(1-correct)
    return np.column_stack([boost().fit(x[t],y[t],sample_weight=w).predict(x[q],raw_score=True)
                            for w in (None,weights/weights.mean())])


def run():
    ids,y,b,known,later,_,_ = load()
    n = len(y)
    df = pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,df.PassengerId)
    with np.load(HISTORY/'aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        unseen = a['new']
    training = np.arange(n)
    test = np.arange(n,len(ids))
    g = df.PassengerId.str[:4].to_numpy()
    x = np.column_stack(matrices(df))
    outer = allocation(g,'d01-full-80177',10)
    inner = allocation(g,'d01-full-inner-79051',4)
    scores = np.full((len(ids),2),np.nan)
    for k in range(10):
        t = training[outer[:n]!=k]
        q = training[outer[:n]==k]
        scores[q] = refit(x,g,y,t,q,inner)
    scores[test] = refit(x,g,y,training,test,inner)
    assert np.isfinite(scores).all()
    decisions = scores>=0
    full_cross = (decisions[:,0]==b)&(decisions[:,1]!=b)
    decisions_replicates = []
    for tag in (*TAGS,*NEW):
        with np.load(PAIRED/f'{tag}.npz') as a:
            np.testing.assert_array_equal(a['ids'],ids)
            v = a['scores']>=0
            decisions_replicates.append((v[:,0]==b)&(v[:,1]!=b))
    def tally(flag):
        wrong = y!=b[:n]
        return dict(all=count(flag[:n],known,wrong),later=count(flag[:n],later,wrong),
              remaining=count(flag[:n],known&unseen[:n],wrong),test=int(flag[n:].sum()),
              test_remaining=int((flag[n:]&unseen[n:]).sum()))
    first = np.sum(decisions_replicates[:3],0)>=2
    second = np.sum(decisions_replicates[3:],0)>=2
    policies = dict(refit_only=full_cross, before=first&second, confirmed=first&second&full_cross,
                    refit_and_first=first&full_cross,refit_and_second=second&full_cross)
    results = {key:tally(v) for key,v in policies.items()}
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,parent=b,fold=outer,scores=scores,
                        first=first,second=second,final_fit=full_cross,confirmed=policies['confirmed'])
    REPORT.write_text(json.dumps(dict(correct=(decisions[:n]==y[:,None]).sum(0).tolist(),validation=results,
             method='Train on ninety percent of labelled bookings for local predictions and on every labelled '
             'booking for final test predictions. Within each fit, difficulty is estimated without the passenger '
             'or any booking companion. Primary confirmatory rule requires the same plain-to-weighted change in '
             'the near-full fit and in a majority of both earlier three-partition panels.'),indent=2)+'\n')
    print(results,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
