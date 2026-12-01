"""Separate hard outcomes from outcomes whose held-booking loss falls as training support grows."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from five_scored_releases_d01 import load
from locate_unresolved_after_pair_training_d01 import OUT as PREVIOUS
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices

OUT = ART/'dec01_weight_reducible_passenger_losses'
REPORT = ROOT/'reports/nov23_matched_learning_curve/weight_reducible_passenger_losses_d01.json'
TAGS = ('d01-learnable-14537','d01-learnable-62653','contiguous')


def weights(small,large):
    small_p = np.column_stack([1-small,small]).clip(.001,.999)
    large_p = np.column_stack([1-large,large]).clip(.001,.999)
    miss = 1-large_p
    improvement = np.clip(np.log(large_p/small_p),0,1)
    return {'hard':1+3*miss, 'gain':1+3*improvement, 'hard_gain':1+3*improvement*miss}


def run():
    ids,y,parent,known,later,_,_ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId)
    with np.load(PREVIOUS/'aligned.npz') as a:
        for key,val in [('ids',ids),('y',y),('parent',parent)]:
            np.testing.assert_array_equal(a[key],val)
        unseen = a['new']
    group = frame.PassengerId.str[:4].to_numpy()
    data = np.column_stack(matrices(frame))
    charge = frame[FEES].gt(0).to_numpy()
    regions = dict(all=np.ones(len(ids),bool),unresolved=unseen,zero=unseen&~charge.any(1)&parent,
                   mixed=unseen&charge[:,[1,2]].any(1)&charge[:,[0,3,4]].any(1)&~parent)
    def tally(action):
        return {k:dict(**count(action[:n],known&m[:n],y!=parent[:n]),later=count(action[:n],later&m[:n],y!=parent[:n]),
                       test=int((action[n:]&m[n:]).sum())) for k,m in regions.items()}
    partitions = {}
    policies = []
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        order,rank = np.unique(group,return_inverse=True)
        outer = np.minimum(4,5*rank//len(order)) if tag=='contiguous' else allocation(group,tag,5)
        inner = allocation(group,tag+'inner',4)
        scores = np.full((len(ids),7),np.nan)
        for k in range(5):
            t = np.flatnonzero(outer[:n]!=k)
            q = np.flatnonzero(outer==k)
            assert not np.isin(group[t],group[q]).any()
            # Each row receives probabilities from the same pair of fits as its inner test-block peers.
            pilot = np.full((len(ids),2),np.nan)
            for j in range(4):
                pool = t[inner[t]!=j]
                target = np.r_[t[inner[t]==j],q[inner[q]==j]]
                subset = pool[inner[pool]==(j+1)%4]
                for col,bank in enumerate((subset,pool)):
                    assert not np.isin(group[bank],group[target]).any()
                    pilot[target,col] = boost().fit(data[bank],y[bank]).predict_proba(data[target])[:,1]
            scores[q,0] = boost().fit(data[t],y[t]).predict(data[q],raw_score=True)
            for i,w in enumerate(weights(pilot[:,0],pilot[:,1]).values()):
                tr = w[t,y[t].astype(int)]
                model = boost().fit(data[t],y[t],sample_weight=tr/tr.mean())
                logits = model.predict(data[q],raw_score=True)
                # Under a label-dependent sampling criterion the fitted class odds multiply by w1/w0.
                scores[q,1+2*i:3+2*i] = np.c_[logits,logits-np.log(w[q,1]/w[q,0])]
        assert np.isfinite(scores).all()
        predictions = scores>=0
        plain,hard,adjusted_hard,gain,adjusted_gain,hard_gain,adjusted_both = (predictions!=parent[:,None]).T
        plans = dict(debiased_hard=adjusted_hard&~plain,debiased_gain=adjusted_gain&~plain,
                     repeat_gain=gain&adjusted_gain&~plain,incremental=adjusted_gain&~adjusted_hard&~plain,
                     confirmed=adjusted_gain&adjusted_both&~plain, hard_learnable=adjusted_both&~plain)
        policies.append(plans)
        partitions[tag] = dict(accuracy=(predictions[:n]==y[:,None]).mean(0).tolist(),
              brier=np.square(expit(scores[:n])-y[:,None]).mean(0).tolist(),actions={z:tally(v) for z,v in plans.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=outer,scores=scores)
        print(tag,partitions[tag]['accuracy'],flush=True)
    repeated = {z:tally(np.stack([p[z] for p in policies]).sum(0)>=2) for z in policies[0]}
    REPORT.write_text(json.dumps(dict(partitions=partitions,repeated=repeated,columns=['ordinary','hard','corrected_hard',
        'reducible','corrected_reducible','hard_and_reducible','corrected_hard_and_reducible'],
        method='Within each outer five-fold whole-booking split use nested 1/4 versus 3/4 training sets to '
        'estimate per-person support-dependent improvement in log loss for both hypothetical outcomes. '
        'Keep the same tree settings and normalize total training weight. Compare ordinary fitting, overweighting '
        'observed difficulties, and overweighting estimated reducible losses. Recalibrate weighted odds using the '
        'two outcome-specific weights available at prediction time. Source probabilities are estimates.'),indent=2)+'\n')
    print(repeated,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
