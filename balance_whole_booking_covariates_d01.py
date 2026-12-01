"""Match held booking covariates without using any transport outcomes."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT=ART/'dec01_balance_whole_booking_covariates'
REPORT=ROOT/'reports/nov23_matched_learning_curve/balance_whole_booking_covariates_d01.json'
TAGS=('balance-42307','balance-20897','contiguous','held_covariate_clusters')
ARMS=('ordinary','size_and_purchase','joint','shuffled_joint')


def booking_design(frame, views, size, code):
    indicators=np.column_stack([size[code]==i for i in [1,2,3,4]]+[size[code]>=5])
    flags=frame[FEES].gt(0).to_numpy()
    retail=flags[:,[1,2]].any(1)
    personal=flags[:,[0,3,4]].any(1)
    category=retail.astype(int)+2*personal.astype(int)
    coarse=np.column_stack([indicators,*[category==i for i in range(4)]])
    fine=np.c_[coarse,*views[:3]]
    def summarize(v):
        values=np.zeros((len(size),v.shape[1]))
        np.add.at(values,code,v)
        return values/size[:,None]
    return summarize(coarse),summarize(fine)


def balancing(features, row_counts, source, target):
    # One tilt per booking. Give each booking its observed number of passengers
    # both in the optimization statistics and when expanding the selected weights.
    v=features[source]
    center=np.average(v,weights=row_counts[source],axis=0)
    scale=np.sqrt(np.average((v-center)**2,weights=row_counts[source],axis=0)).clip(.15)
    x=((features-center)/scale).clip(-6,6)
    selected=x[source]
    target_mean=np.average(x[target],weights=row_counts[target],axis=0)
    baseline=np.log(row_counts[source]/row_counts[source].sum())
    def loss(theta):
        score=baseline+selected@theta
        norm=logsumexp(score)
        mass=np.exp(score-norm)
        return norm-target_mean@theta+.15*(theta@theta), selected.T@mass-target_mean+.30*theta
    result=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',
                   options={'maxiter':200,'ftol':1.e-11})
    if not result.success:
        raise RuntimeError(result.message)
    weights=np.exp(np.clip(selected@result.x,-4,4)).clip(.20,5)
    weights/=np.average(weights,weights=row_counts[source])
    before=np.linalg.norm(np.average(selected,weights=row_counts[source],axis=0)-target_mean)
    after=np.linalg.norm(np.average(selected,weights=row_counts[source]*weights,axis=0)-target_mean)
    ess=(row_counts[source]@weights)**2/(row_counts[source]@weights**2)/row_counts[source].sum()
    return weights,dict(moment_error_before=float(before),moment_error_after=float(after),
                        relative_row_ess=float(ess),max_weight=float(weights.max()))


def run():
    ids,y,base,known,later,common,quiet,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    groups=frame.PassengerId.str[:4].astype(int).to_numpy()
    orders,code,size=np.unique(groups,return_inverse=True,return_counts=True)
    code=code.ravel()
    views=matrices(frame)
    x=np.column_stack(views)
    coarse,fine=booking_design(frame,views,size,code)
    normalized=((fine-fine.mean(0))/fine.std(0).clip(.15)).clip(-5,5)
    # Strata are defined from the public, unlabeled rows. A cohort's labels
    # are then excluded as a unit when evaluating transfer across populations.
    cohort=KMeans(n_clusters=7,n_init=8,random_state=90803).fit_predict(normalized)
    eligible=~np.isin(groups[:n],np.unique(groups[:n][later]))
    wrong=y!=base[:n]
    decisions=[]
    scopes=dict(all=known,common=known&common[:n],persistent=known&quiet[:n],late=later)
    def stats(flag):
        return {key:count(flag[:n],m,wrong) for key,m in scopes.items()}|{'test':int(flag[n:].sum())}
    test_orders=np.unique(code[n:])
    train_orders=np.unique(code[:n])
    assert not np.intersect1d(train_orders,test_orders).size
    test_matching={name:balancing(v,size,train_orders,test_orders)[1]
                   for name,v in [('size_and_purchase',coarse),('joint',fine)]}
    OUT.mkdir(exist_ok=True)
    results={}
    for tag in TAGS:
        if tag=='held_covariate_clusters':
            fold=cohort[code]
        elif tag=='contiguous':
            fold=4*groups//(groups.max()+1)
        else:
            fold=allocation(groups,tag,4)
        raw=np.full((len(ids),len(ARMS)),np.nan)
        fit_info=[]
        for k in np.unique(fold):
            t=np.flatnonzero(eligible&(fold[:n]!=k))
            q=np.flatnonzero(fold==k)
            assert not np.isin(groups[t],groups[q]).any()
            source=np.unique(code[t])
            target=np.unique(code[q])
            old,old_fit=balancing(coarse,size,source,target)
            new,new_fit=balancing(fine,size,source,target)
            replacement=new.copy()
            rng=np.random.default_rng(52453+k)
            # Preserve the association with booking size in the shuffled control.
            for band in np.unique(size[source]):
                inside=size[source]==band
                replacement[inside]=rng.permutation(new[inside])
            weights=(np.ones(len(source)),old,new,replacement)
            fit_info.append(dict(valid_people=len(q),training_people=len(t),coarse=old_fit,joint=new_fit))
            for i,w in enumerate(weights):
                row_weights=w[np.searchsorted(source,code[t])]
                row_weights/=row_weights.mean()
                raw[q,i]=boost().fit(x[t],y[t],sample_weight=row_weights).predict(x[q],raw_score=True)
        assert np.isfinite(raw).all()
        native,coarse_action,joint,shuffled=((raw>=0)!=base[:,None]).T
        rules=dict(joint=joint, only_joint=joint&~native,
                   beyond_weight_control=joint&~native&~shuffled,
                   different_from_all=joint&~native&~shuffled&~coarse_action)
        decisions.append(rules)
        results[tag]=dict(matching=fit_info,
            correct=dict(zip(ARMS,((raw[:n][known]>=0)==y[known,None]).sum(0).tolist(),strict=True)),
            actions={key:stats(flag) for key,flag in rules.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,raw=raw,**rules)
    stable={key:np.stack([r[key] for r in decisions]).sum(0)>=3 for key in decisions[0]}
    results['repeated']={key:stats(flag) for key,flag in stable.items()}
    np.savez_compressed(OUT/'actions.npz',ids=ids,y=y,parent=base,**stable)
    REPORT.write_text(json.dumps(dict(reference=59199611,test_moment_balance=test_matching,
        results=results,method='Use one weight per booking, with maximum entropy tilting toward observable '
        'means of the held roster. Compare size/spending mix, the full measured profile and shuffling '
        'full weights within booking size. Held bookings never supply training labels, including every '
        'reserved later booking. K-means holdout assigns complete bookings using only observable fields. '
        'Concentration and error statistics are measured separately. Test moment matching uses no transport labels.'),
        indent=2)+'\n')
    for key in TAGS:
        print(key,results[key]['correct'])
    print(results['repeated'])


if __name__=='__main__':
    with threadpool_limits(1):
        run()
