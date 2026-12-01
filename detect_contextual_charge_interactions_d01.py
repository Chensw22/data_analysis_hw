"""Test joint deviations from contextual positive-amount quantiles on held bookings."""
import json
from itertools import combinations

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT = ART / 'dec01_detect_contextual_charge_interactions'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/detect_contextual_charge_interactions_d01.json'
TAGS = ('quantile-receipts-58451', 'quantile-receipts-22409', 'contiguous')
ARMS = ('ordinary', 'raw_interactions', 'conditional_additive', 'conditional_interactions')


def standardized_amounts(context, amounts, grow, ask):
    residual = np.zeros((len(ask), amounts.shape[1]))
    raw = residual.copy()
    coverage = []
    for j, charges in enumerate(amounts.T):
        support = grow[charges[grow] > 0]
        where = np.flatnonzero(charges[ask] > 0)
        query = ask[where]
        if not len(query):
            continue
        observed = np.log1p(charges[support])
        baselines = np.quantile(observed, [.2, .5, .8])
        predictions = []
        for probability in (.2, .5, .8):
            model = lgb.LGBMRegressor(objective='quantile', alpha=probability, n_estimators=90,
                                      learning_rate=.06, num_leaves=12, min_child_samples=35,
                                      reg_lambda=4, n_jobs=1, verbosity=-1)
            model.fit(context[support], observed)
            predictions.append(model.predict(context[query]))
        lower, median, upper = np.sort(np.stack(predictions), axis=0)
        actual = np.log1p(charges[query])
        contextual_scale = np.where(actual >= median, upper-median, median-lower).clip(.4)
        common_scale = np.where(actual >= baselines[1],
                                baselines[2]-baselines[1], baselines[1]-baselines[0]).clip(.4)
        residual[where,j] = ((actual-median)/contextual_scale).clip(-4,4)
        raw[where,j] = ((actual-baselines[1])/common_scale).clip(-4,4)
        coverage.append(float(np.mean((actual >= lower) & (actual <= upper))))
    return residual, raw, coverage


def dependence(values, active):
    i, j = np.asarray(list(combinations(range(values.shape[1]),2))).T
    valid = active[:,i] & active[:,j]
    first, second = values[:,i], values[:,j]
    same_high = np.minimum(first,second).clip(0,4)
    same_low = np.minimum(-first,-second).clip(0,4)
    opposing = (first-second).clip(-4,4) * (first*second<0)
    return np.column_stack([same_high*valid,same_low*valid,opposing*valid])


def correct(x, offset, outcomes, length):
    train = np.column_stack([np.ones(len(x)), x])
    a = train[:length]
    scale = a.std(0).clip(.5)
    scale[0] = 1.
    train = train / scale
    a = train[:length]
    prior = offset[:length]
    penalty = np.r_[3., np.full(a.shape[1]-1,18.)]
    def objective(coef):
        logits = prior + a @ coef
        residual = expit(logits) - outcomes
        return ((np.logaddexp(0,logits)-outcomes*logits).sum()+np.sum(penalty*coef**2),
                a.T @ residual + 2*penalty*coef)
    fit = minimize(objective, np.zeros(a.shape[1]), jac=True, method='L-BFGS-B',
                   options={'maxiter':300,'ftol':1.e-10})
    if not fit.success:
        raise ValueError(fit.message)
    return offset[length:] + train[length:] @ fit.x


def fold_model(context, native, amounts, labels, groups, train, query, bank):
    scores, coverage = [], []
    for fold in (0,1):
        grow = train[bank[train] != fold]
        calibrate = train[bank[train] == fold]
        ask = np.r_[calibrate,query]
        assert not np.isin(groups[grow], groups[ask]).any()
        model = boost().fit(native[grow], labels[grow])
        probabilities = model.predict_proba(native[ask])[:,1].clip(.002,.998)
        base = logit(probabilities)
        res, raw, covered = standardized_amounts(context, amounts, grow, ask)
        active = amounts[ask] > 0
        standard = np.c_[base/4, raw, active]
        conditional = np.c_[standard,res]
        raw_joint = np.c_[standard,dependence(raw,active)]
        res_joint = np.c_[conditional,dependence(res,active)]
        scores.append(np.stack([correct(x,base,labels[calibrate],len(calibrate))
                               for x in (standard,raw_joint,conditional,res_joint)],axis=1))
        coverage.append(covered)
    return np.mean(scores,axis=0),np.mean(coverage,axis=0)


def main():
    ids,y,anchor,known,later,common,quiet,_ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId)
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    reg,amount_view,berth,party = matrices(frame)
    amounts = frame[FEES].fillna(0).to_numpy()
    active = amounts>0
    mixed = active[:,[1,2]].any(1)&active[:,[0,3,4]].any(1)
    context = np.c_[reg,berth,party,active,frame[FEES].isna().to_numpy()]
    native = np.c_[reg,amount_view,berth,party]
    fresh = ~np.isin(group[:n],np.unique(group[:n][later]))
    wrong = anchor[:n] != y
    scopes = dict(all=known,common=known&common[:n],persistent=known&quiet[:n],
                  mixed=known&mixed[:n],mixed_persistent=known&mixed[:n]&quiet[:n],later=later)
    def stats(flag):
        return {key:count(flag[:n],m,wrong) for key,m in scopes.items()} | {'test':int(flag[n:].sum())}
    OUT.mkdir(exist_ok=True)
    results, actions = {}, []
    for tag in TAGS:
        fold = group*4//(group.max()+1) if tag=='contiguous' else allocation(group,tag,4)
        bank = allocation(group,tag+'quantile-stage',2)
        scores = np.full((len(ids),len(ARMS)),np.nan)
        coverage = []
        for k in range(4):
            fit = np.flatnonzero(fresh&(fold[:n]!=k))
            ask = np.flatnonzero(fold==k)
            scores[ask],measure = fold_model(context,native,amounts,y,group,fit,ask,bank)
            coverage.append(measure.tolist())
        assert np.isfinite(scores).all()
        verdict = scores>=0
        control,raw,additive,joint = (verdict!=anchor[:,None]).T
        rules = dict(joint=joint, mixed_joint=joint&mixed,
                     beyond_additive=joint&mixed&~additive,
                     unique_joint=joint&mixed&~additive&~raw&~control)
        actions.append(rules)
        results[tag] = dict(quantile_intervals=coverage,
                            correct=dict(zip(ARMS,((verdict[:n][known])==y[known,None]).sum(0).tolist(),strict=True)),
                            mixed_correct=dict(zip(ARMS,((verdict[:n][known&mixed[:n]])==
                                                       y[known&mixed[:n],None]).sum(0).tolist(),strict=True)),
                            actions={key:stats(v) for key,v in rules.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,scores=scores,**rules)
        print(tag,results[tag]['mixed_correct'],results[tag]['actions']['unique_joint'],flush=True)
    repeated={key:np.stack([a[key] for a in actions]).sum(0)>=2 for key in actions[0]}
    results['repeated'] = {key:stats(v) for key,v in repeated.items()}
    np.savez_compressed(OUT/'actions.npz',ids=ids,y=y,parent=anchor,**repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611,arms=ARMS,results=results,
        method='Predict the 20th, 50th and 80th percentiles of each positive log charge from only non-amount '
               'manifest and active/missing indicators. Use different orders to fit corrections to a full '
               'ordinary tree, comparing joint residual evidence with the same interactions of unconditional '
               'positive-amount ranks and additive contextual residuals. Only use price interactions for pairs '
               'of observed positive charges, and assess unique joint corrections in mixed baskets. No later '
               'bookings train the tree, conditional quantiles, or probability corrections.'),indent=2)+'\n')
    print(results['repeated'])


if __name__=='__main__':
    with threadpool_limits(1):
        main()
