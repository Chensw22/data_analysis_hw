"""Fit outcome corrections with slopes shared across similar observable cohorts."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT=ART/'dec01_share_residual_slopes_between_passenger_cohorts'
REPORT=ROOT/'reports/nov23_matched_learning_curve/share_residual_slopes_between_passenger_cohorts_d01.json'
TAGS=('task-share-84713','task-share-39217','contiguous')
MODES=('native','pooled','independent','linked','shuffled')


def cohort_fields(frame):
    spent=frame[FEES].gt(0).to_numpy()
    retail=spent[:,[1,2]].any(1)
    personal=spent[:,[0,3,4]].any(1)
    category=retail.astype(int)+2*personal.astype(int)
    task_table=pd.DataFrame(dict(origin=frame.HomePlanet.fillna('?'),category=category))
    codes=task_table.groupby(list(task_table),sort=True).ngroup().to_numpy()
    cabin=frame.Cabin.str.split('/',expand=True)
    age=frame.Age.fillna(28).to_numpy()
    group=frame.PassengerId.str[:4]
    size=group.map(group.value_counts()).to_numpy()
    total=np.log1p(frame[FEES].sum(axis=1))
    design=np.c_[age/45,np.maximum(0,age-20)/45,frame.Age.isna(),
                  frame.CryoSleep.eq(True),frame.CryoSleep.isna(),size==1,size>=3,
                  pd.get_dummies(cabin[0].fillna('?'),dtype=float),cabin[2].eq('S'),
                  pd.to_numeric(cabin[1]).fillna(0)/1200,
                  total/6,np.log1p(frame[FEES].fillna(0).to_numpy())/5]
    return codes,design


def regularizer(domain, view, training, seed):
    # The similarity graph is estimated using features of training orders only.
    m=domain.max()+1
    count=np.bincount(domain[training],minlength=m)
    profile=np.zeros((m,view.shape[1]))
    np.add.at(profile,domain[training],view[training])
    profile=(profile+3*view[training].mean(0))/(count[:,None]+3)
    distance=cdist(profile,profile,'sqeuclidean')
    np.fill_diagonal(distance,np.inf)
    neighbours=np.argsort(distance,axis=1,kind='stable')[:,:3]
    bandwidth=np.median(np.take_along_axis(distance,neighbours,axis=1)).clip(.05)
    strength=np.zeros_like(distance)
    np.put_along_axis(strength,neighbours,np.exp(-np.take_along_axis(distance,neighbours,axis=1)/bandwidth),axis=1)
    affinity=(strength+strength.T)/2
    laplacian=np.diag(affinity.sum(1))-affinity
    np.testing.assert_allclose(laplacian.sum(1),0.,atol=1.e-10)
    order=np.random.default_rng(seed).permutation(m)
    return laplacian,laplacian[np.ix_(order,order)]


def residual_fit(x,domain,y,base,t,q,link):
    m=domain.max()+1
    x=np.c_[np.ones(len(x)),x]
    width=x.shape[1]
    z=x[t]
    codes=domain[t]
    target=y[t].astype(float)
    prior=base[t]
    conditional=link is not None
    def objective(flat):
        effect=flat[:width]
        shared=z@effect
        if conditional:
            personal=flat[width:].reshape(m,width)
            shared=shared+np.sum(z*personal[codes],axis=1)
        score=prior+shared
        error=expit(score)-target
        loss=(np.logaddexp(0,score)-target*score).sum()+8*(effect@effect)
        grad=z.T@error+16*effect
        if conditional:
            personal_grad=np.zeros_like(personal)
            np.add.at(personal_grad,codes,z*error[:,None])
            reg=link@personal
            loss+=np.sum(personal*reg)
            grad=np.r_[grad,(personal_grad+2*reg).ravel()]
        return loss,grad
    initial=np.zeros(width*(m+1 if conditional else 1))
    opt=minimize(objective,initial,jac=True,method='L-BFGS-B',options={'maxiter':240,'ftol':1.e-10})
    if not opt.success:
        raise RuntimeError(opt.message)
    correction=x[q]@opt.x[:width]
    if conditional:
        correction+=np.sum(x[q]*opt.x[width:].reshape(m,width)[domain[q]],axis=1)
    return base[q]+correction


def fold_scores(features, covariates, domain, groups, y, t, q, rotation, seed):
    normalized=((covariates-covariates[t].mean(0))/covariates[t].std(0).clip(.15)).clip(-5,5)
    graph,shuffle=regularizer(domain,normalized,t,seed)
    eye=24*np.eye(domain.max()+1)
    output=[]
    for i in range(2):
        learn=t[rotation[t]!=i]
        calibration=t[rotation[t]==i]
        query=np.r_[calibration,q]
        assert not np.isin(groups[learn],groups[query]).any()
        probability=boost().fit(features[learn],y[learn]).predict_proba(features[query])[:,1]
        offset=np.zeros(len(features))
        offset[query]=logit(probability.clip(.001,.999))
        profile=np.c_[normalized,offset/4]
        options=(None,eye,eye+38*graph,eye+38*shuffle)
        out=np.column_stack([offset[q],*[residual_fit(profile,domain,y,offset,calibration,q,link)
                                         for link in options]])
        output.append(out)
    return np.mean(output,axis=0)


def run():
    ids,y,parent,known,later,common,quiet,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    groups=frame.PassengerId.str[:4].astype(int).to_numpy()
    x=np.column_stack(matrices(frame))
    domain,covariates=cohort_fields(frame)
    early=~np.isin(groups[:n],np.unique(groups[:n][later]))
    wrong=parent[:n]!=y
    regions=dict(all=known,common=known&common[:n],persistent=known&quiet[:n],late=later)
    def stats(flag):
        return {name:count(flag[:n],mask,wrong) for name,mask in regions.items()} | {'test':int(flag[n:].sum())}
    OUT.mkdir(exist_ok=True)
    result={}
    proposals=[]
    for tag in TAGS:
        fold=groups*4//(groups.max()+1) if tag=='contiguous' else allocation(groups,tag,4)
        rotation=allocation(groups,tag+'split',2)
        scores=np.full((len(ids),len(MODES)),np.nan)
        for k in range(4):
            train=np.flatnonzero(early & (fold[:n]!=k))
            query=np.flatnonzero(fold==k)
            assert not np.isin(groups[train],groups[query]).any()
            scores[query]=fold_scores(x,covariates,domain,groups,y,train,query,rotation,91001+k)
        assert np.isfinite(scores).all()
        native,pooled,independent,linked,sham=((scores>=0)!=parent[:,None]).T
        rules=dict(linked=linked,new_after_pooled=linked&~native&~pooled,
                   unique_link=linked&~native&~pooled&~independent&~sham,
                   corroborated=linked&independent&~pooled&~native)
        proposals.append(rules)
        result[tag]=dict(correct=dict(zip(MODES,((scores[:n][known]>=0)==y[known,None]).sum(0).tolist(),
                                          strict=True)),actions={name:stats(flag) for name,flag in rules.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,scores=scores,**rules)
    accepted={key:np.stack([m[key] for m in proposals]).sum(0)>=2 for key in proposals[0]}
    result['repeated']={key:stats(flag) for key,flag in accepted.items()}
    np.savez_compressed(OUT/'actions.npz',ids=ids,y=y,parent=parent,**accepted)
    REPORT.write_text(json.dumps(dict(reference=59199611,cohorts=int(domain.max()+1),modes=MODES,results=result,
        method='Partition forecasts by recorded home planet and purchase type, estimate a shared correction '
               'and then allow cohort-specific slopes. Compare independent shrinkage, smooth transfer '
               'between three nearest unlabeled cohort profiles, and a permuted cohort graph. '
               'Use disjoint grow/calibration orders in each whole-order split. Reserved later '
               'bookings are excluded from both stages. The scored anchor is used only for evaluation.'),
        indent=2)+'\n')
    for tag in TAGS:
        print(tag,result[tag]['correct'])
    print(result['repeated'])


if __name__=='__main__':
    with threadpool_limits(1):
        run()
