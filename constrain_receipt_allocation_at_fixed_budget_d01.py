"""Test order-held outcomes under a monotone reallocation axis at fixed bill total."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT=ART/'dec01_constrain_receipt_allocation_at_fixed_budget'
REPORT=ROOT/'reports/nov23_matched_learning_curve/constrain_receipt_allocation_at_fixed_budget_d01.json'
TAGS=('allocation-39319','allocation-46093','contiguous')
MODES=('ordinary_charges','factorized_charges','increasing_retail','decreasing_retail')


def coordinates(frame):
    values=frame[FEES]
    amount=values.fillna(0).to_numpy()
    retail=amount[:,[1,2]]
    personal=amount[:,[0,3,4]]
    r=retail.sum(1)
    p=personal.sum(1)
    total=r+p
    rfrac=np.divide(retail,np.maximum(1.,r)[:,None])
    pfrac=np.divide(personal,np.maximum(1.,p)[:,None])
    share=np.divide(r,np.maximum(1.,total),out=np.zeros(len(total)),where=total>0)
    observed=np.c_[np.log1p(total),values.isna(),amount>0,rfrac[:,:1],pfrac[:,:2]]
    # The last coordinate is the only feature that changes when transferring
    # a bill between the two families at fixed total and within-family shares.
    return np.c_[observed,share],np.c_[observed,np.log1p(amount)],(r>0)&(p>0)


def fit(x,y,train,query,direction,mixed):
    model=boost()
    if direction:
        use=np.zeros(x.shape[1],int)
        use[-1]=direction
        model.set_params(monotone_constraints=use.tolist(),monotone_constraints_method='advanced')
    model.fit(x[train],y[train])
    if direction:
        example=x[query[mixed[query]][:96]].copy()
        left=example.copy()
        right=example.copy()
        left[:,-1]=.15
        right[:,-1]=.85
        shift=model.predict(right,raw_score=True)-model.predict(left,raw_score=True)
        assert np.all(direction*shift>=-1.e-9)
    return model.predict(x[query],raw_score=True)


def run():
    ids,y,parent,known,later,common,quiet,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId)
    group=frame.PassengerId.str[:4].astype(int).to_numpy()
    reg,_,berth,party=matrices(frame)
    budgets,raw,mixed=coordinates(frame)
    contextual=np.column_stack([reg,berth,party])
    base=np.column_stack([contextual,raw])
    allocation_features=np.column_stack([contextual,budgets])
    early=~np.isin(group[:n],np.unique(group[:n][later]))
    wrong=parent[:n]!=y
    regions=dict(all=known,common=known&common[:n],persistent=known&quiet[:n],late=later,
                 mixed=known&mixed[:n],mixed_negative=known&mixed[:n]&~parent[:n],
                 persistent_mixed=known&quiet[:n]&mixed[:n])
    def score(mask):
        return {key:count(mask[:n],m,wrong) for key,m in regions.items()}|{'test':int(mask[n:].sum())}
    OUT.mkdir(exist_ok=True)
    results={}
    masks=[]
    for tag in TAGS:
        fold=group*4//(group.max()+1) if tag=='contiguous' else allocation(group,tag,4)
        raw_scores=np.empty((len(ids),len(MODES)))
        for k in range(4):
            train=np.flatnonzero(early&(fold[:n]!=k))
            query=np.flatnonzero(fold==k)
            assert not np.isin(group[train],group[query]).any()
            for j,(design,direction) in enumerate(((base,0),(allocation_features,0),(allocation_features,1),
                                                   (allocation_features,-1))):
                raw_scores[query,j]=fit(design,y,train,query,direction,mixed)
        assert np.isfinite(raw_scores).all()
        predicted=raw_scores>=0
        ordinary,factorized,forward,reverse=(predicted!=parent[:,None]).T
        rules=dict(forward=mixed&forward, factorized=mixed&factorized&~ordinary,
                   ordered=mixed&forward&~ordinary&~factorized,
                   unique_order=mixed&forward&~ordinary&~factorized&~reverse)
        masks.append(rules)
        results[tag]=dict(all_correct=dict(zip(MODES,np.sum((predicted[:n]==y[:,None])&known[:,None],axis=0).tolist(),strict=True)),
                         mixed_correct=dict(zip(MODES,np.sum((predicted[:n]==y[:,None])&(known&mixed[:n])[:,None],
                                                             axis=0).tolist(),strict=True)),
                         actions={name:score(flag) for name,flag in rules.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,scores=raw_scores,**rules)
    stable={key:np.stack([m[key] for m in masks]).sum(0)>=2 for key in masks[0]}
    results['repeated']={key:score(flag) for key,flag in stable.items()}
    np.savez_compressed(OUT/'actions.npz',ids=ids,y=y,parent=parent,**stable)
    REPORT.write_text(json.dumps(dict(reference=59199611,modes=MODES,results=results,method=
        'Split bills into total spending, purchase/missingness indicators, within-family shares and the '
        'fraction allocated to retail. All arms share all nonbilling covariates. An increasing or decreasing '
        'constraint applies solely to the final retail share; the other coordinates do not vary under this '
        'hypothetical reallocation. Compare the same decomposition without a slope constraint and a raw '
        'charge control. All reserved later bookings are excluded from every training set.'),
        indent=2)+'\n')
    for tag in TAGS:print(tag,results[tag]['mixed_correct'])
    print(results['repeated'])


if __name__=='__main__':
    with threadpool_limits(1):
        run()
