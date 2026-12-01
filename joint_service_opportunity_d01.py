"""Class-specific dependencies between service participation with fixed conditional marginals."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from five_scored_releases_d01 import load
from nested_consensus_error_students_n30 import boost
from overlap_manifest_error_repairs_d01 import OUT as PREVIOUS
from paired_view_interactions_n28 import matrices

OUT = ART/'dec01_joint_service_opportunity'
REPORT = ROOT/'reports/nov23_matched_learning_curve/joint_service_opportunity_d01.json'


def marginals(context, payments, y, train, query):
    observed = np.isfinite(payments[train])
    fit_x = np.c_[context[train],y[train]]
    ask_x = np.vstack([np.c_[context[query],np.full(len(query),v)] for v in (0,1)])
    predictions = []
    for j in range(payments.shape[1]):
        rows = observed[:,j]
        model = boost().fit(fit_x[rows],payments[train[rows],j]>0)
        predictions.append(model.predict_proba(ask_x)[:,1])
    return np.stack(predictions,axis=1).reshape(2,len(query),-1).clip(.001,.999)


def coefficient(payments,p):
    used = payments>0
    event = np.where(used,p,1-p)
    amplitude = np.minimum(p,1-p)
    value = np.where(np.isfinite(payments),np.where(used,1.,-1.)*amplitude/event,0)
    independent = np.where(np.isfinite(payments),np.log(event),0).sum(1)
    return independent,value


def excess(z,w):
    delta = z*w
    high,low = 1+delta,1-delta
    plus,minus = high.prod(1),low.prod(1)
    correction = np.log((plus+minus)/2)
    grad = (plus[:,None]*z/high - minus[:,None]*z/low)/(plus+minus)[:,None]
    return correction,grad


def estimate(z,positive):
    def objective(w):
        correction,grad = excess(z,w)
        return -correction.sum()+3*(w@w),-grad.sum(0)+6*w
    bounds = [(0 if positive else -.98,.98)]*z.shape[1]
    # Positive and service-substitution starts avoid the zero-gradient symmetric state.
    starts = [np.full(z.shape[1],.5)]
    if not positive:
        _,eigenvectors = np.linalg.eigh(z.T@z-np.diag((z*z).sum(0)))
        starts += [.7*eigenvectors[:,-1],np.array([.5,-.5,-.5,.5,.5])]
    fits = [minimize(objective,w,jac=True,method='L-BFGS-B',bounds=bounds) for w in starts]
    best = min(fits,key=lambda m:m.fun)
    if not best.success:
        raise RuntimeError(best.message)
    return best.x


def run():
    ids,y,parent,known,later,_,_ = load()
    n = len(y)
    f = pd.concat([pd.read_csv(ROOT/'data/raw'/name) for name in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,f.PassengerId)
    with np.load(PREVIOUS/'aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        remaining = a['uncovered']
    reg,fees,berth,party = matrices(f)
    context = np.c_[reg,berth,party]
    raw = np.c_[context,fees]
    payments = f[FEES].to_numpy()
    paid = payments>0
    mixed = paid[:,[1,2]].any(1)&paid[:,[0,3,4]].any(1)
    g = f.PassengerId.str[:4].to_numpy()
    areas = dict(all=np.ones(len(ids),bool),remaining=remaining,zero=remaining&~paid.any(1)&parent,
                 mixed=remaining&mixed&~parent)
    def stats(v):
        return {key:dict(**count(v[:n],m[:n]&known,y!=parent[:n]),later=count(v[:n],m[:n]&later,y!=parent[:n]),
                         test=int((v[n:]&m[n:]).sum())) for key,m in areas.items()}
    OUT.mkdir(exist_ok=True)
    report = {}
    actions = []
    for tag in ('d01-service-31391','d01-service-74113','contiguous'):
        order,rank = np.unique(g,return_inverse=True)
        fold = np.minimum(4,5*rank//len(order)) if tag=='contiguous' else allocation(g,tag,5)
        inner = allocation(g,tag+'inner',3)
        scores = np.full((len(ids),7),np.nan)
        likelihood = np.full((n,4),np.nan)
        loading = []
        for k in range(5):
            t = np.flatnonzero(fold[:n]!=k)
            q = np.flatnonzero(fold==k)
            assert not np.isin(g[t],g[q]).any()
            oof = np.full((len(t),5),np.nan)
            for j in range(3):
                active = inner[t]==j
                qt = t[active]
                p = marginals(context,payments,y,t[~active],qt)
                oof[active] = p[y[qt].astype(int),np.arange(len(qt))]
            trained = coefficient(payments[t],oof)[1]
            shared = estimate(trained,False)
            query_p = marginals(context,payments,y,t,q)
            log_pr = boost().fit(context[t],y[t]).predict(context[q],raw_score=True)
            prior = boost().fit(raw[t],y[t]).predict(raw[q],raw_score=True)
            ll = []
            fit_record = []
            for cls in (False,True):
                z = trained[y[t]==cls]
                aligned,joint = estimate(z,True),estimate(z,False)
                base,qa = coefficient(payments[q],query_p[int(cls)])
                ll.append(base[:,None] + np.column_stack([np.zeros(len(q)),excess(qa,shared)[0],
                                                     excess(qa,aligned)[0],excess(qa,joint)[0]]))
                fit_record.append([shared.tolist(),aligned.tolist(),joint.tolist()])
            loading.append(fit_record)
            ratio = ll[1]-ll[0]
            scores[q] = np.c_[prior, log_pr[:,None]+ratio, prior+ratio[:,3]-ratio[:,0],
                               prior+ratio[:,3]-ratio[:,2]]
            labelled = q[q<n]
            likelihood[labelled] = np.stack(ll)[y[labelled].astype(int),np.flatnonzero(q<n)]
        assert np.isfinite(scores).all() and np.isfinite(likelihood).all()
        direct,ind,pooled,positive,both,adjusted,signed = ((scores>=0)!=parent[:,None]).T
        rules = dict(joint=both, extra=both&~ind, dependence_only=both&~ind&~pooled,
                     class_signed_only=both&~ind&~pooled&~positive, adjust_full=adjusted&~direct,
                     replicated_direction=both&adjusted&~direct&~ind, signed_on_full=signed&~direct)
        report[tag] = dict(correct=((scores[:n]>=0)==y[:,None]).sum(0).tolist(),
                           mean_log_likelihood=likelihood.mean(0).tolist(),loadings=loading,
                           proposals={a:stats(v) for a,v in rules.items()})
        actions.append(rules)
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=scores,likelihood=likelihood,fold=fold)
        print(tag,report[tag]['correct'],report[tag]['mean_log_likelihood'],flush=True)
    repeated = {z:stats(np.stack([a[z] for a in actions]).sum(0)>=2) for z in actions[0]}
    REPORT.write_text(json.dumps(dict(partitions=report,repeated=repeated,
            columns=['direct_full','independent','shared_loadings','positive_loadings','signed_loadings',
                     'direct_plus_dependence','direct_plus_signed_over_positive'],
            method='Under each candidate outcome, estimate per-service activity probabilities from registered '
            'fields, cabin and peers. Estimate an equal-weight two-state mixture from out-of-fold training '
            'marginals while preserving each marginal exactly. Permit signed facility loadings, compare with '
            'nonnegative loadings, loadings shared across outcomes, and independent service participation. '
            'Missing activity observations integrate out.'),indent=2)+'\n')
    print(repeated,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
