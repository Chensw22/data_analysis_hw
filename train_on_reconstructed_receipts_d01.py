"""Train outcome models on cross-fitted bill reconstructions with missingness retained."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from complete_joint_manifest_fields_d01 import features, manifest
from integrate_conditional_bill_distributions_d01 import OUT as IMPUTE, TAGS, samples_for_field
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT=ART/'dec01_train_on_reconstructed_receipts'
REPORT=ROOT/'reports/nov23_matched_learning_curve/train_on_reconstructed_receipts_d01.json'
MODES=('native','point','many')


def complete(raw,levels,peer,groups,t,q,seed):
    assert not np.isin(groups[t],groups[q]).any()
    designs=np.repeat(raw[q,None,:],5,axis=1)
    for j in range(5):
        field=raw.shape[1]-5+j
        missing=~np.isfinite(raw[q,field])
        if not missing.any():
            continue
        median,draws,*_=samples_for_field(raw,levels,peer,t,q[missing],j,seed)
        designs[missing,0,field]=median
        designs[missing,1:,field]=draws[:,::4]
    assert np.isfinite(designs[:,:,-5:]).all()
    known=np.broadcast_to(np.isfinite(raw[q])[:,None,:],designs.shape)
    np.testing.assert_array_equal(designs[known],np.broadcast_to(raw[q,None,:],designs.shape)[known])
    return designs


def fold_fit(raw,levels,peer,group,y,train,query,inner,seed):
    original=~np.isfinite(raw)
    def x(value,rows):
        # Keep the original flags even after replacing bill fields.
        return np.c_[features(value,levels,peer[rows]),original[rows]]
    filled=np.repeat(raw[train,None,:],5,axis=1)
    need=original[train,-5:].any(1)
    for j in range(2):
        t=train[inner[train]!=j]
        q=need&(inner[train]==j)
        filled[q]=complete(raw,levels,peer,group,t,train[q],seed+171*j)
    assert np.isfinite(filled[:,:,-5:]).all()
    held=complete(raw,levels,peer,group,train,query,seed+2381)
    baseline=boost().fit(x(raw[train],train),y[train]).predict_proba(x(raw[query],query))[:,1]
    predictions=[]
    for j in range(5):
        model=boost().fit(x(filled[:,j],train),y[train])
        predictions.append(model.predict_proba(x(held[:,j],query))[:,1])
    return np.column_stack([baseline,predictions[0],np.mean(predictions[1:],axis=0)])


def run():
    ids,y,base,known,later,common,quiet,_=load()
    n=len(y)
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/a) for a in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,f.PassengerId)
    group=f.PassengerId.str[:4].to_numpy()
    raw,levels=manifest(f)
    peer=matrices(f)[-1]
    eligible=(~np.isfinite(raw[:,-5:])).any(1)
    early=~np.isin(group[:n],np.unique(group[:n][later]))
    wrong=y!=base[:n]
    areas=dict(all=known,common=known&common[:n],persistent=known&quiet[:n],late=later)
    def stats(v):
        return {name:count(v[:n],mask,wrong) for name,mask in areas.items()} | {'test':int(v[n:].sum())}
    results={}
    masks=[]
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        with np.load(IMPUTE/f'{tag}.npz') as archive:
            np.testing.assert_array_equal(archive['ids'],ids)
            np.testing.assert_array_equal(archive['y'],y)
            fold=archive['fold']
            previous=archive['p']
        inner=allocation(group,tag+'augment',2)
        p=np.full((len(ids),len(MODES)),np.nan)
        for k in range(4):
            train=np.flatnonzero(early&(fold[:n]!=k))
            query=np.flatnonzero(eligible&(fold==k))
            p[query]=fold_fit(raw,levels,peer,group,y,train,query,inner,31219+k)
        assert np.isfinite(p[eligible]).all()
        original,point,average=((p>=.5)!=base[:,None]).T
        marginal=(previous[:,2]>=.5)!=base
        actions=dict(average=eligible&average,average_new=eligible&average&~original,
                     independently_supported=eligible&average&~original&marginal,
                     only_training_revision=eligible&average&~original&~marginal&~point)
        masks.append(actions)
        rows=known&eligible[:n]
        results[tag]=dict(correct=dict(zip(MODES,((p[:n][rows]>=.5)==y[rows,None]).sum(0).tolist(),strict=True)),
                          actions={name:stats(v) for name,v in actions.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,p=p,fold=fold,**actions)
    final={name:np.stack([m[name] for m in masks]).sum(0)>=2 for name in masks[0]}
    results['repeated']={name:stats(v) for name,v in final.items()}
    REPORT.write_text(json.dumps(dict(reference=59199611,results=results,method=
        'Cross-fit amount-model estimates for missing bills inside each outer learning set. Fit the '
        'transport learner on the same complete and reconstructed training roster for each draw. '
        'Preserve the original missing flags in training and prediction. Compare native missing handling, '
        'point fills, and predictions averaged across four draws with distinct learners. Reserved late '
        'bookings are never included in training.'),
        indent=2)+'\n')
    for tag in TAGS:print(tag,results[tag]['correct'])
    print(results['repeated'])


if __name__=='__main__':
    with threadpool_limits(1):
        run()
