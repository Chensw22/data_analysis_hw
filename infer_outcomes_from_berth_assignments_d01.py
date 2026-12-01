"""Marginalize passenger outcomes under alternative assignments of the same cabins within each booking."""
import json
from itertools import permutations, product

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from five_scored_releases_d01 import load
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from replicate_common_manifest_twins_n30 import allocations
from tabicl_pair_evidence_n30 import TAGS

OUT = ART/'dec01_conditional_berth_assignment'
REPORT = ROOT/'reports/nov23_matched_learning_curve/infer_outcomes_from_berth_assignments_d01.json'


def prepare(frame):
    group = frame.PassengerId.str[:4]
    cabin = frame.Cabin.str.split('/',expand=True)
    seat = pd.get_dummies(pd.DataFrame(dict(deck=cabin[0],side=cabin[2])).fillna('?'),dtype=float)
    inventory = seat.groupby(group).transform('mean').to_numpy()
    c = seat.to_numpy()
    age = frame.Age.fillna(28).to_numpy()/35
    charge = np.log1p(frame[FEES].fillna(0).to_numpy())/5
    x = np.c_[np.ones(len(frame)),age,frame.Age.lt(13),frame.CryoSleep.eq(True),
              frame.CryoSleep.isna(),frame.VIP.eq(True),charge,frame.HomePlanet.eq('Earth')]
    # The class-dependent preference for a berth can vary with age, sleep and service use.
    h = np.c_[np.ones(len(frame)),age,frame.CryoSleep.eq(True),charge[:,[1,2]].max(1),charge[:,[0,3,4]].max(1)]
    reg,bills,_,party = matrices(frame)
    base = np.c_[reg,bills,party,inventory]
    parts = []
    for members in frame.groupby(group,sort=False).indices.values():
        m = members[cabin.iloc[members,0].notna().to_numpy()]
        if len(m)<2 or len(np.unique(c[m],axis=0))<2:
            continue
        unique,code = np.unique(c[m],axis=0,return_inverse=True)
        perms = np.array(sorted(set(permutations(code))))
        delta = unique[perms] - c[m]
        linear = np.einsum('ig,pic->pgc',x[m],delta).reshape(len(perms),-1)
        dependent = np.einsum('ih,pic->pihc',h[m],delta).reshape(len(perms),len(m),-1)
        parts.append((m,linear,dependent))
    return base,c,parts


def fit(parts,y,shuffle):
    rng = np.random.default_rng(40123)
    designs = []
    for m,linear,dep in parts:
        response = rng.permutation(y[m]) if shuffle else y[m]
        designs.append(np.c_[linear, np.einsum('i,pih->ph',response.astype(float),dep)])
    edges = np.array([0,*np.cumsum([len(v) for v in designs])])
    rows = np.repeat(np.arange(len(parts)),np.diff(edges))
    d = np.vstack(designs)
    def loss(w):
        logits = d @ w
        mx = np.maximum.reduceat(logits,edges[:-1])
        pr = np.exp(logits-mx[rows])
        den = np.add.reduceat(pr,edges[:-1])
        return (mx+np.log(den)).sum()+3*np.dot(w,w), d.T @ (pr/den[rows]) + 6*w
    out = minimize(loss,np.zeros(d.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':300,'ftol':1.e-10})
    if not out.success:
        raise RuntimeError(out.message)
    return out.x


def posterior(part,w,baseline):
    m,linear,dep = part
    dims = linear.shape[1]
    states = np.array(list(product((0.,1.),repeat=len(m))))
    prior = np.log1p(-baseline).sum() + states @ (np.log(baseline)-np.log1p(-baseline))
    delta = linear @ w[:dims] + states @ (dep @ w[dims:]).T
    # Delta compares each arrangement's utility to the recorded arrangement.
    # The recorded arrangement therefore has unnormalized mass exactly one.
    likelihood = -logsumexp(delta,axis=1)
    return softmax(prior+likelihood) @ states


def main():
    ids,y,b,known,later,five,hard = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    group = frame.PassengerId.str[:4].to_numpy()
    x,c,parts = prepare(frame)
    complete = np.c_[x,c]
    eligible = np.zeros(len(ids),bool)
    for m,_,_ in parts:
        eligible[m] = True
    assert len(parts)==673
    OUT.mkdir(exist_ok=True)
    plans,quality = {},{}
    for tag in TAGS:
        raw = np.full((len(ids),4),np.nan)
        for t,q in allocations(tag,ids,y,group):
            assert not np.isin(group[t],group[q]).any()
            pilot = boost().fit(x[t],y[t]).predict_proba(x[q])[:,1].clip(.001,.999)
            direct = boost().fit(complete[t],y[t]).predict_proba(complete[q])[:,1]
            raw[q] = np.c_[pilot,direct,pilot,pilot]
            train = np.zeros(len(ids),bool)
            train[t] = True
            query = np.zeros(len(ids),bool)
            query[q] = True
            source = [p for p in parts if train[p[0][0]]]
            target = [p for p in parts if query[p[0][0]]]
            for j,sham in enumerate((False,True)):
                w = fit(source,y,sham)
                for part in target:
                    m = part[0]
                    assert query[m].all()
                    raw[m,2+j] = posterior(part,w,raw[m,0])
        assert np.isfinite(raw).all()
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=raw,eligible=eligible)
        use = eligible[:n]
        quality[tag] = dict(accuracy=np.mean((raw[:n][use]>=.5)==y[:,None][use],axis=0).tolist(),
                            brier=np.mean((raw[:n][use]-y[:,None][use])**2,axis=0).tolist())
        base,direct,real,sham = ((raw>=.5)!=b[:,None]).T
        plans[tag] = dict(assignment=eligible&real,only_real=eligible&real&~base&~sham,
                          corroborated=eligible&real&direct&~base&~sham,novel=eligible&real&~direct&~base&~sham)
        print(tag,quality[tag],flush=True)
    fits = list(plans.values())
    plans['majority'] = {k:np.stack([p[k] for p in fits]).sum(0)>=2 for k in fits[0]}
    def measure(m):
        return dict(all=count(m[:n],known,y!=b[:n]),later=count(m[:n],later,y!=b[:n]),test=int(m[n:].sum()))
    areas = dict(eligible=eligible,five=eligible&five,shared=eligible&hard)
    results = {tag:{k:{r:measure(m & a) for r,a in areas.items()} for k,m in plan.items()} for tag,plan in plans.items()}
    results.update(quality=quality,columns=['inventory_only','ordinary_personal_cabin','assignment','within_booking_shuffled_label'],
                   coverage={r:dict(labelled=int((known&a[:n]).sum()),errors=int((known&a[:n]&(y!=b[:n])).sum()),
                                    test=int(a[n:].sum())) for r,a in areas.items()},
                   method='Condition on the unordered cabin inventory in each booking. Fit the conditional '
                   'likelihood of its observed berth assignment over all distinct permutations of the recorded '
                   'deck/side multiset. Enumerate the joint binary states of the booking to infer passenger '
                   'outcomes given this assignment and a baseline that cannot see the individual cabin. '
                   'Matched control shuffles outcomes within training bookings preserving booking outcome counts.')
    REPORT.write_text(json.dumps(results,indent=2)+'\n')
    print(results['coverage'],results['majority'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
