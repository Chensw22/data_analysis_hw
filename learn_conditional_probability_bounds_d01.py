"""Fit separate conditional limits for unexpectedly positive and unexpectedly negative passenger outcomes."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from five_scored_releases_d01 import load
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from replicate_common_manifest_twins_n30 import allocations
from tabicl_pair_evidence_n30 import TAGS

OUT = ART/'dec01_conditional_probability_bounds'
REPORT = ROOT/'reports/nov23_matched_learning_curve/learn_conditional_probability_bounds_d01.json'


def calibrate(s, context, y, bank, ask, mode):
    # The ordinary calibration has the same conditional location and slope terms
    # as the bounded models. Additional parameters affect the two tails separately.
    centre = np.column_stack((np.ones(len(s)),s,context,s[:,None]*context))
    limit = np.ones((len(s),1)) if mode == 'constant' else np.column_stack((np.ones(len(s)),context))
    width = centre.shape[1]
    h = limit.shape[1]
    start = np.zeros(width if mode == 'ordinary' else width + 2*h)
    start[1] = 1
    if mode != 'ordinary':
        start[[width,width+h]] = -2.1
    penalty = np.full(len(start),8.)
    penalty[:2] = [1.,3.]
    if mode != 'ordinary':
        penalty[width:] = 4.
        penalty[[width,width+h]] = 2.
    def parts(theta,q):
        core = expit(centre[q] @ theta[:width])
        if mode == 'ordinary':
            return core,None,None,None
        left = expit(limit[q] @ theta[width:width+h])
        right = expit(limit[q] @ theta[width+h:])
        return core * (1-.45*right) + (1-core)*.45*left,core,left,right
    def loss(theta):
        p,core,left,right = parts(theta,bank)
        p = p.clip(1.e-10,1-1.e-10)
        residual = p-y[bank]
        if mode == 'ordinary':
            grad = centre[bank].T @ residual
        else:
            dp = residual/(p*(1-p))
            grad = np.r_[centre[bank].T @ (dp*(1-.45*(left+right))*core*(1-core)),
                         limit[bank].T @ (dp*(1-core)*.45*left*(1-left)),
                         limit[bank].T @ (-dp*core*.45*right*(1-right))]
        diff = theta-start
        value = -np.log(np.where(y[bank],p,1-p)).sum() + .5*np.dot(penalty*diff,diff)
        return value,grad+penalty*diff
    opt = minimize(loss,start,method='L-BFGS-B',jac=True,options={'maxiter':350,'ftol':1.e-8})
    if not opt.success:
        raise RuntimeError(opt.message)
    return parts(opt.x,ask)[0]


def main():
    ids,y,base,known,later,same,hard = load()
    n = len(y)
    f = pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(f.PassengerId.to_numpy(str),ids)
    g = f.PassengerId.str[:4].to_numpy()
    costs = f[FEES]
    active = costs.gt(0).to_numpy()
    raw = np.column_stack(matrices(f))
    ctx = np.column_stack((f.HomePlanet.eq('Earth'),f.HomePlanet.eq('Mars'),f.CryoSleep.eq(True),
                           f.CryoSleep.isna(),f.Age.lt(13),f.Age.isna(),f.Cabin.isna(),
                           active[:,[1,2]].any(1),active[:,[0,3,4]].any(1),costs.isna().any(axis=1),
                           (active[:,[1,2]].any(1) & active[:,[0,3,4]].any(1)),
                           f.PassengerId.str[:4].duplicated(keep=False))).astype(float)
    OUT.mkdir(exist_ok=True)
    plans,native = {},{}
    for tag in TAGS:
        p = np.full((len(ids),4),np.nan)
        for tr,q in allocations(tag,ids,y,g):
            assert not np.isin(g[q],g[tr]).any()
            preds = []
            for grow,cal in GroupKFold(2,shuffle=True,random_state=51217).split(tr,groups=g[tr]):
                train,bank = tr[grow],tr[cal]
                assert not np.isin(g[train],g[bank]).any()
                ix = np.r_[bank,q]
                mdl = boost().fit(raw[train],y[train])
                s = mdl.predict(raw[ix],raw_score=True)
                ix_bank = np.arange(len(bank))
                ix_ask = np.arange(len(bank),len(ix))
                preds.append(np.column_stack([expit(s[ix_ask]),*[calibrate(s,ctx[ix],y[bank],ix_bank,ix_ask,k)
                    for k in ('ordinary','constant','conditional')]]))
            p[q] = np.mean(preds,axis=0)
        assert np.isfinite(p).all() and np.all((p>0)&(p<1))
        native[tag] = dict(accuracy=np.mean((p[:n]>=.5)==y[:,None],axis=0).tolist(),
                           brier=np.mean((p[:n]-y[:,None])**2,axis=0).tolist())
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,probabilities=p)
        pilot,ordinary,constant,conditional = ((p>=.5)!=base[:,None]).T
        plans[tag] = dict(ordinary=ordinary,conditional=conditional,both_bounds=conditional & constant & ~ordinary,
                          limits_only=conditional & ~constant & ~ordinary,
                          changed_core=conditional & ~pilot & ~ordinary)
        print(tag,native[tag],flush=True)
    sets = list(plans.values())
    plans['majority'] = {k:np.stack([s[k] for s in sets]).sum(0)>=2 for k in sets[0]}
    def stats(m):
        return dict(all=count(m[:n],known,y!=base[:n]),later=count(m[:n],later,y!=base[:n]),test=int(m[n:].sum()))
    areas = dict(all=np.ones(len(ids),bool),five=same,shared=hard,
                 shared_unbilled=hard & ~active.any(1),shared_paid=hard & active.any(1))
    results = {tag:{k:{z:stats(v&m) for z,m in areas.items()} for k,v in rows.items()} for tag,rows in plans.items()}
    results.update(native=native,columns=['raw_pilot','ordinary','constant_limits','conditional_limits'],
                   method='Fit bounded response curves to booking-held-out scores from half of the outer training '
                   'bookings. Compare subgroup-dependent asymmetric limits to constant limits and logistic '
                   'calibration with the same conditional slope and location. These limits describe outcome '
                   'frequencies under the model and do not establish label corruption.')
    REPORT.write_text(json.dumps(results,indent=2)+'\n')
    print({k:(v['all'],v['shared']) for k,v in results['majority'].items()},flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        main()
