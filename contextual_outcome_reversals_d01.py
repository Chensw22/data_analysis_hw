"""Test whether transport evidence reverses direction in particular passenger contexts."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from five_scored_releases_d01 import load
from nested_consensus_error_students_n30 import boost
from overlap_manifest_error_repairs_d01 import OUT as OVERLAP
from paired_view_interactions_n28 import matrices

OUT = ART/'dec01_contextual_outcome_reversals'
REPORT = ROOT/'reports/nov23_matched_learning_curve/contextual_outcome_reversals_d01.json'


def summarize_arms(x, q, weights, positive_slope):
    center, raw = (x @ weights).T
    spread = np.logaddexp(0, raw) if positive_slope else raw
    low = expit(center-spread)
    high = expit(center+spread)
    observed = (1-q)*low + q*high
    return observed, low, high, raw


def estimate(x, q, y, test_x, test_q, positive_slope):
    # A member's latent binary state has probability q. Its effect in a given
    # context can be protective, harmful or absent in the unrestricted model.
    weights = np.zeros((x.shape[1],2))
    weights[0,1] = np.log(np.expm1(1.5)) if positive_slope else 1.5
    anchor = weights.copy()
    def objective(v):
        w = v.reshape(weights.shape)
        probability, low, high, raw = summarize_arms(x,q,w,positive_slope)
        p = probability.clip(1e-10,1-1e-10)
        d = (p-y)/(p*(1-p))
        left = (1-q)*low*(1-low)
        right = q*high*(1-high)
        grad_center = d*(right+left)
        grad_spread = d*(right-left)*(expit(raw) if positive_slope else 1)
        penalty = 8 * np.square(w-anchor).sum()
        loss = -np.where(y,np.log(p),np.log1p(-p)).sum() + penalty
        grad = x.T@np.c_[grad_center,grad_spread] + 16*(w-anchor)
        return loss,grad.ravel()
    opt = minimize(objective,weights.ravel(),jac=True,method='L-BFGS-B',
                   options={'maxiter':300,'ftol':2e-9})
    if not opt.success:
        raise RuntimeError(opt.message)
    return summarize_arms(test_x,test_q,opt.x.reshape(weights.shape),positive_slope)


def context_basis(context,train):
    # Same fixed random interaction basis and ridge strength for both models.
    standard = ((context-context[train].mean(0))/np.maximum(context[train].std(0),.22)).clip(-4,4)
    rng = np.random.default_rng(73781)
    proj = rng.normal(size=(standard.shape[1],72))/np.sqrt(standard.shape[1])
    hidden = np.tanh(standard@proj + rng.uniform(-1,1,72))
    return np.c_[np.ones(len(context)),standard,hidden]


def run():
    ids,y,parent,known,later,_,_ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId)
    with np.load(OVERLAP/'aligned.npz') as a:
        for k,v in [('ids',ids),('y',y),('parent',parent)]:
            np.testing.assert_array_equal(a[k],v)
        unresolved = a['uncovered']
    group = frame.PassengerId.str[:4].to_numpy()
    reg,fees,berth,party = matrices(frame)
    designs = dict(receipt=(np.c_[reg,fees],np.c_[reg,berth,party]),
                   location=(np.c_[reg,berth],np.c_[reg,fees,party]))
    charges = frame[FEES].gt(0).to_numpy()
    zero = ~charges.any(1)
    mixed = charges[:,[1,2]].any(1) & charges[:,[0,3,4]].any(1)
    areas = dict(all=np.ones(len(ids),bool),unresolved=unresolved,
                 zero_positive=unresolved&zero&parent,mixed_negative=unresolved&mixed&~parent)
    result = {}
    flags = []
    OUT.mkdir(exist_ok=True)
    def stats(m):
        return {key:{'all':count(m[:n]&scope[:n],known,parent[:n]!=y),
                     'later':count(m[:n]&scope[:n],later,parent[:n]!=y),
                     'test':int((m[n:]&scope[n:]).sum())} for key,scope in areas.items()}
    idx = np.arange(len(ids))
    for tag in ('d01-reversal-7817','d01-reversal-6521','contiguous'):
        _,ordered = np.unique(group,return_inverse=True)
        folds = np.minimum(4,5*ordered//(ordered.max()+1)) if tag=='contiguous' else allocation(group,tag,5)
        inner = allocation(group,tag+'inner',3)
        partition = {}
        policies = {}
        packet = {}
        for name,(signal,context) in designs.items():
            scores = np.full((len(ids),6),np.nan)
            for k in range(5):
                t = np.flatnonzero(folds[:n]!=k)
                q = idx[folds==k]
                assert not np.isin(group[t],group[q]).any()
                latent = np.zeros(len(t))
                for j in range(3):
                    inner_q = inner[t]==j
                    inner_t = t[~inner_q]
                    assert not np.isin(group[inner_t],group[t[inner_q]]).any()
                    latent[inner_q] = boost().fit(signal[inner_t],y[inner_t]).predict_proba(signal[t[inner_q]])[:,1]
                query_latent = boost().fit(signal[t],y[t]).predict_proba(signal[q])[:,1]
                x = context_basis(context,t)
                restricted = estimate(x[t],latent,y[t],x[q],query_latent,True)[0]
                free,lo,hi,_ = estimate(x[t],latent,y[t],x[q],query_latent,False)
                collapsed = np.where(hi>=lo,free,(hi+lo)/2)
                scores[q] = np.c_[query_latent,restricted,free,collapsed,lo,hi]
            assert np.isfinite(scores).all()
            decision = scores[:,:4]>=.5
            reversed_direction = scores[:,5] < scores[:,4]
            changed = (decision!=parent[:,None])
            reverse_specific = reversed_direction & changed[:,2] & ~changed[:,1] & ~changed[:,3]
            policies.update({name+'_raw':changed[:,2],name+'_beats_monotone':changed[:,2]&~changed[:,1],
                             name+'_specific_reversal':reverse_specific,name+'_inverted_context':reversed_direction})
            def quality(mask):
                return dict(n=int(mask.sum()),accuracy=(decision[:n][mask]==y[mask,None]).mean(0).tolist(),
                            logloss=[log_loss(y[mask],v,labels=[False,True]) for v in scores[:n,:4][mask].T])
            partition[name] = dict(all=quality(np.ones(n,bool)),unresolved=quality(known&unresolved[:n]),
                                   inverted_labelled=int(reversed_direction[:n].sum()),
                                   inverted_test=int(reversed_direction[n:].sum()))
            packet[name] = scores
        policies['either_specific'] = policies['receipt_specific_reversal']|policies['location_specific_reversal']
        policies['both_outrank_monotone'] = policies['receipt_beats_monotone']&policies['location_beats_monotone']
        flags.append(policies)
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,folds=folds,**packet)
        result[tag] = dict(performance=partition,selections={name:stats(m) for name,m in policies.items()})
        print(tag,partition['receipt']['all'],partition['location']['all'],flush=True)
    majority={key:np.stack([z[key] for z in flags]).sum(0)>=2 for key in flags[0]}
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,parent=parent,**majority)
    result['majority']={name:stats(m) for name,m in majority.items()}
    result['method']=('Fresh raw-field five-fold validation by complete bookings, with three-fold inner '
        'out-of-sample probabilities for the latent personal or spatial state. The two response arms estimate '
        'P(transport|state=0,context) and P(transport|state=1,context). The monotone comparison requires a nonnegative '
        'effect, while a second matched control collapses only reversed arms of the unrestricted model to their midpoint. '
        'Outcome-state probabilities are model proxies and inferred reversals do not identify causal effects. '
        'Historical release and difficult cohort are used only for retrospective comparison.')
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    print(result['majority']['either_specific'],result['majority']['both_outrank_monotone'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
