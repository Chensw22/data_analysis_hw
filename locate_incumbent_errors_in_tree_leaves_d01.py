"""Fit error probabilities directly in transferable tree leaves against the scored release."""
import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from refit_tree_leaf_readouts_d01 import TAGS, estimate, leaf_features
from scored_missing_receipts_d01 import load

OUT=ART/'dec01_locate_incumbent_errors_in_tree_leaves'
REPORT=ROOT/'reports/nov23_matched_learning_curve/locate_incumbent_errors_in_tree_leaves_d01.json'
ARMS=('ordinary','outcome_leaves','independent_pilot_error_leaves','combined')


def predict(x, labels, parent, wrong, conf, group, categories, train, query, inner, pilot_folds):
    # The task for the second tree uses only false decisions from its own
    # nested out-of-fold ordinary model, without using incumbent labels.
    outputs=[]
    for j in range(3):
        grow=train[inner[train]!=j]
        readout=train[inner[train]==j]
        ask=np.r_[readout,query]
        assert not np.isin(group[grow],group[ask]).any()
        error=np.zeros(len(grow),bool)
        for bank in range(3):
            held=pilot_folds[grow]==bank
            fit=grow[~held]
            donor=grow[held]
            assert not np.isin(group[fit],group[donor]).any()
            p=boost().fit(x[fit],labels[fit]).predict(x[donor])
            error[held]=p!=labels[donor]
        direct=boost().fit(x[grow],labels[grow])
        exposure=boost().fit(x[grow],error)
        support=direct.predict(x[ask],raw_score=True)*np.where(parent[ask],-1,1)
        sparse=csr_matrix(np.column_stack([np.ones(len(ask)),support/3,conf[ask]/3,
                                         parent[ask],categories[ask]==0,categories[ask]==3]))
        width=len(readout)
        outcome_leaf=direct.booster_.predict(x[ask],pred_leaf=True)
        error_leaf=exposure.booster_.predict(x[ask],pred_leaf=True)
        regular=leaf_features(outcome_leaf[:width],outcome_leaf)
        challenge=leaf_features(error_leaf[:width],error_leaf)
        bases=(sparse,hstack([sparse,regular],format='csr'),hstack([sparse,challenge],format='csr'),
               hstack([sparse,regular,challenge],format='csr'))
        predictions=[estimate(v,-conf[ask],wrong[readout],width) for v in bases]
        outputs.append(np.stack(predictions,axis=1))
    return np.mean(outputs,axis=0)


def run():
    ids,y,base,known,later,common,quiet,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    group=frame.PassengerId.str[:4].astype(int).to_numpy()
    paid=frame[FEES].gt(0).to_numpy()
    category=paid[:,[1,2]].any(1).astype(int)+2*paid[:,[0,3,4]].any(1).astype(int)
    early=known&~np.isin(group[:n],np.unique(group[:n][later]))
    x=np.column_stack(matrices(frame))
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as archive:
        np.testing.assert_array_equal(ids,archive['ids'])
        conf=archive['conf']
    wrong=y!=base[:n]
    areas=dict(all=known,common=known&common[:n],persistent=known&quiet[:n],late=later,
               zero=known&(category[:n]==0),mixed=known&(category[:n]==3))
    def stats(flag):
        return {name:count(flag[:n],m,wrong) for name,m in areas.items()}|{'test':int(flag[n:].sum())}
    results={}
    masks=[]
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        fold=group*4//(group.max()+1) if tag=='contiguous' else allocation(group,tag,4)
        inner=allocation(group,tag+'anchor-leaves',3)
        pilot=allocation(group,tag+'native-error-pilot',3)
        scores=np.full((len(ids),len(ARMS)),np.nan)
        for k in range(4):
            t=np.flatnonzero(early&(fold[:n]!=k))
            q=np.flatnonzero(fold==k)
            assert not np.isin(group[t],group[q]).any()
            scores[q]=predict(x,y,base,wrong,conf,group,category,t,q,inner,pilot)
        assert np.isfinite(scores).all()
        prior,outcome,error,joint=(scores>0).T
        rules=dict(joint=joint,joint_increment=joint&~prior,
                   agree_all=joint&~prior&outcome&error, unique_error=joint&error&~prior&~outcome)
        masks.append(rules)
        results[tag]=dict(actions={key:stats(flag) for key,flag in rules.items()},
                          brier=np.square(expit(scores[:n][known])-wrong[known,None]).mean(0).tolist())
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,scores=scores,**rules)
    stable={name:np.stack([p[name] for p in masks]).sum(0)>=2 for name in masks[0]}
    results['repeated']={name:stats(flag) for name,flag in stable.items()}
    REPORT.write_text(json.dumps(dict(reference=59199611,arms=ARMS,results=results,method=
        'Grow leaves on transport outcomes or nested out-of-fold training errors of a plain pilot. '
        'Estimate whether the scored incumbent is wrong using separate bookings, with the archive confidence '
        'as a fixed offset. All three stages exclude the outer query and every reserved late booking. '
        'The incumbent and its confidence were selected using previously studied local labels.'
    ),indent=2)+'\n')
    print(results['repeated'])


if __name__=='__main__':
    with threadpool_limits(1):
        run()
