"""Compare smoothing the five bill shares with matched changes of total spend."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from compare_common_error_twins_n30 import keys
from estimate_repeated_profile_effects_d01 import opposite_witness
from five_scored_releases_d01 import load
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices

REPORT = ROOT/'reports/nov23_matched_learning_curve/smooth_observed_baskets_d01.json'
OUT = ART/'dec01_smooth_observed_baskets'


def make_features(frame, original, noise, mode):
    paid = original > 0
    values = np.where(paid, original, 0.)
    original_total = values.sum(1)
    if mode == 'shares':
        new = values * np.exp(noise)
        new *= (original_total / np.maximum(new.sum(1), 1e-12))[:,None]
        np.testing.assert_allclose(new.sum(1), original_total, atol=1e-7)
    else:
        new = values * np.exp(noise[:,:1])
    observed = frame.copy()
    changed = np.where(paid,new,original)
    np.testing.assert_array_equal(changed > 0, paid)
    np.testing.assert_array_equal(np.isnan(changed), np.isnan(original))
    observed[FEES] = changed
    return np.column_stack(matrices(observed))


def run():
    ids,y,parent,known,later,_,hard = load()
    f = pd.concat([pd.read_csv(ROOT/'data/raw'/name) for name in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,f.PassengerId)
    with np.load(ART/'dec01_compare_new_error_coverage/aligned.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        remaining = hard & ~a['stable'].any(1)
    n = len(y)
    g = f.PassengerId.str[:4].to_numpy()
    personal = keys(f)['personal']
    others,_ = opposite_witness(personal[:n],g[:n],y)
    # At test time exact matching is measured against labelled bookings only.
    eligible = np.r_[others==0,~np.isin(personal[n:],personal[:n])]
    original = f[FEES].to_numpy()
    multi = (original>0).sum(1)>=2
    raw = np.column_stack(matrices(f))
    masks = dict(all=np.ones(len(ids),bool),several_facilities=multi,remaining=remaining,
                 remaining_without_identical_records=remaining & eligible)
    wrong = y!=parent[:n]
    def compare(action):
        result = {}
        for k,m in masks.items():
            x = action & m
            result[k] = dict(**count(x[:n],known,wrong),test=int(x[n:].sum()))
        return result
    def feature_draws(seed):
        rng = np.random.default_rng(seed)
        train_noise = rng.normal(0,.25,(2,*original.shape))
        test_noise = rng.normal(0,.25,(2,*original.shape))
        def data(noise,mode):
            return [raw,*[make_features(f,original,sign*z,mode) for z in noise for sign in (-1,1)]]
        return {kind:(data(train_noise,kind),data(test_noise,kind)) for kind in ('shares','total')}
    OUT.mkdir(exist_ok=True)
    partitions = {}
    changes = []
    for step, tag in enumerate(('d01-smooth-18371','d01-smooth-89303','contiguous')):
        _,rank = np.unique(g,return_inverse=True)
        folds = np.minimum(4,5*rank//(rank.max()+1)) if tag=='contiguous' else allocation(g,tag,5)
        seeds = feature_draws(70937+step)
        seeds['unperturbed'] = ([raw]*5,[raw])
        probabilities = np.empty((len(ids),3))
        for k in range(5):
            train = np.flatnonzero(folds[:n]!=k)
            query = np.flatnonzero(folds==k)
            assert not np.isin(g[train],g[query]).any()
            for col, name in enumerate(('unperturbed','shares','total')):
                draws, evaluate = seeds[name]
                input_x = np.vstack([x[train] for x in draws])
                target = np.tile(y[train],len(draws))
                model = boost().fit(input_x,target,sample_weight=np.full(len(target),1/len(draws)))
                probabilities[query,col] = np.mean([model.predict_proba(x[query])[:,1] for x in evaluate],axis=0)
        assert np.isfinite(probabilities).all()
        decision = probabilities>=.5
        base,shares,total = decision.T
        plans = dict(shares_only=(base==parent)&(total==parent)&(shares!=parent),
                     shares_cross=(base==parent)&(shares!=parent),
                     total_cross=(base==parent)&(total!=parent),
                     both_cross=(base==parent)&(shares!=parent)&(total!=parent))
        partitions[tag] = dict(correct=(decision[:n]==y[:,None]).sum(0).tolist(),
                               brier=np.square(probabilities[:n]-y[:,None]).mean(0).tolist(),
                               differences={p:compare(a) for p,a in plans.items()})
        changes.append(plans)
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,probabilities=probabilities)
        print(tag,partitions[tag]['correct'],flush=True)
    repeated = {p:compare(np.stack([z[p] for z in changes]).sum(0)>=2) for p in changes[0]}
    REPORT.write_text(json.dumps(dict(scopes={k:compare(m)[k] for k,m in masks.items()},partitions=partitions,
        replicated=repeated,columns=['unperturbed','shares','total'],
        method='Two paired lognormal perturbation draws and their antithetic values for training, '
        'then two independent paired draws for prediction. Apply the same perturbation scale of .25 '
        'in log space. Preserve observed zeros, missing entries and positive support. Share smoothing '
        'keeps total spend, total smoothing keeps shares. The unperturbed control also replicates '
        'rows and uses identical sample weights. All booking features are recomputed for each draw.'),indent=2)+'\n')
    print(repeated,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
