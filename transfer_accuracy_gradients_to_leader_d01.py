"""Compare logistic and bounded local decision objectives using fixed held-model evidence."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from scored_missing_receipts_d01 import load
from train_neural_accuracy_boundary_d01 import OUT as NEURAL, TAGS

OUT=ART/'dec01_transfer_accuracy_gradients_to_leader'
REPORT=ROOT/'reports/nov23_matched_learning_curve/transfer_accuracy_gradients_to_leader_d01.json'
ARMS=('logistic_base','smooth_base','logistic_evidence','smooth_evidence')


def train(design, offset, truth, t, q):
    scale=np.maximum(design[t].std(0),.10)
    x=((design-design[t].mean(0))/scale).clip(-6,6)
    x=np.c_[np.ones(len(x)),x]
    sign=2*truth[t].astype(float)-1
    columns=x[t]*sign[:,None]
    prior=offset[t]*sign
    penalty=np.r_[4.,np.full(x.shape[1]-1,10.)]
    start=np.zeros(x.shape[1])
    result=[]
    for temperature in (None, .8, .4):
        def objective(weights):
            margin=prior+columns@weights
            if temperature is None:
                loss=np.logaddexp(0,-margin)
                derivative=-expit(-margin)
            else:
                # Bounded error count, regularized toward the same frozen incumbent.
                error=expit(-margin/temperature)
                loss=2*temperature*error
                derivative=-2*error*(1-error)
            return float(loss.sum()+np.dot(penalty,weights**2)), columns.T@derivative+2*penalty*weights
        fit=minimize(objective,start,jac=True,method='L-BFGS-B',options={'maxiter':300})
        if not fit.success:
            raise RuntimeError(fit.message)
        start=fit.x
        if temperature in (None,.4):
            result.append(offset[q]+x[q]@start)
    return np.column_stack(result)


def run():
    ids,y,base,known,later,common,quiet,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId)
    groups=frame.PassengerId.str[:4].to_numpy()
    charges=frame[FEES].gt(0).to_numpy()
    paid=charges.any(1)
    mixed=charges[:,[1,2]].any(1)&charges[:,[0,3,4]].any(1)
    party=frame.PassengerId.str[:4].map(frame.PassengerId.str[:4].value_counts()).eq(1).to_numpy()
    early=np.r_[known&~later,np.zeros(len(ids)-n,bool)]
    assert not np.isin(groups[early],groups[:n][later]).any()
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as archive:
        np.testing.assert_array_equal(ids,archive['ids'])
        offset=-archive['conf']
    wrong=y!=base[:n]
    scopes=dict(all=known,common=known&common[:n],persistent=known&quiet[:n],late=later,
                zero=known&~paid[:n],mixed=known&mixed[:n])
    def stats(flag):
        return {key:count(flag[:n],mask,wrong) for key,mask in scopes.items()} | {'test':int(flag[n:].sum())}
    masks=[]
    results={}
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        with np.load(NEURAL/f'{tag}.npz') as archive:
            np.testing.assert_array_equal(archive['ids'],ids)
            fold=archive['fold']
            direct=archive['scores']*np.where(base,-1,1)[:,None]
        plain,focal,bounded,mix=direct.T
        raw=np.c_[base,offset,paid,mixed,party,plain]
        evidence=np.c_[raw,focal-plain,bounded-plain,mix-plain]
        inner=allocation(groups,tag+'calibration',4)
        scores=np.full((len(ids),4),np.nan)
        for k in range(4):
            for j in range(4):
                t=np.flatnonzero(early&(fold==k)&(inner!=j))
                q=np.flatnonzero((fold==k)&(inner==j))
                assert not np.isin(groups[t],groups[q]).any()
                scores[q]=np.column_stack([train(design,offset,wrong,t,q) for design in (raw,evidence)])
        assert np.isfinite(scores).all()
        a,b,c,d=(scores>0).T
        rules=dict(transfer=d,require_intervention=d&~b,objective_specific=d&~c,
                   new_from_both=d&~a&~b&~c)
        masks.append(rules)
        results[tag]=dict(actions={key:stats(v) for key,v in rules.items()},
            net_count_vs_incumbent=(((base[:n,None]^(scores[:n]>0))==y[:,None]).sum(0)
                                    -np.sum(base[:n]==y)).tolist())
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=scores,**rules)
    repeated={key:np.stack([r[key] for r in masks]).sum(0)>=2 for key in masks[0]}
    results['repeated']={key:stats(v) for key,v in repeated.items()}
    REPORT.write_text(json.dumps(dict(reference=59199611,arms=ARMS,results=results,method=
        'Read the score of each neural training objective from the same held-booking fit. Use other '
        'earlier bookings inside the corresponding holdout to fit a logistic or bounded classification '
        'correction to archive confidence. Compare matched features with and without the neural '
        'interventions. The bounded loss reuses the converged logistic solution before reducing '
        'temperature. No reserved later labels train any score or offset.'
    ),indent=2)+'\n')
    print(results['repeated'])


if __name__=='__main__':
    with threadpool_limits(1):
        run()
