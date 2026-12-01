"""Impute missing bills by integrating label-free conditional amount distributions."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from complete_joint_manifest_fields_d01 import features, manifest
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT=ART/'dec01_integrate_conditional_bill_distributions'
REPORT=ROOT/'reports/nov23_matched_learning_curve/integrate_conditional_bill_distributions_d01.json'
TAGS=('bill-dist-59183','bill-dist-37633','contiguous')
MODES=('native','median','conditional','shared_draw','unconditional')


def amount_index(amount):
    positive=amount[amount>0]
    boundaries=np.unique(np.quantile(positive,np.linspace(.15,.85,6)))
    code=np.where(amount>0,1+np.searchsorted(boundaries,amount,side='right'),0)
    return code,boundaries


def samples_for_field(raw,levels,peer,train,q,field,seed):
    field=raw.shape[1]-5+field
    t=train[np.isfinite(raw[train,field])]
    amount=raw[t,field]
    code,bounds=amount_index(amount)
    asked=np.r_[t,q]
    incomplete=raw[asked].copy()
    incomplete[:,field]=np.nan
    x=features(incomplete,levels,peer[asked])
    forest=boost().fit(x[:len(t)],code)
    p=forest.predict_proba(x[len(t):])
    classes=forest.classes_
    pools=[np.sort(amount[code==j]) for j in classes]
    uncond=np.repeat((np.bincount(code,minlength=code.max()+1)[classes]/len(code))[None,:],len(q),axis=0)
    def draw(probability,u):
        cumulative=np.cumsum(probability,axis=1)
        cls=np.minimum((u[:,:,None]>cumulative[:,None,:]).sum(2),len(classes)-1)
        previous=np.c_[np.zeros(len(probability)),cumulative[:,:-1]]
        floor=np.take_along_axis(previous,cls,axis=1)
        mass=np.take_along_axis(probability,cls,axis=1)
        quantile=((u-floor)/np.maximum(mass,1.e-12)).clip(0,1)
        out=np.empty_like(u)
        for k,pool in enumerate(pools):
            hit=cls==k
            out[hit]=np.quantile(pool,quantile[hit])
        return out
    base=np.arange(16)[None,:]/16
    # Fixed, dispersed integration points prevent large changes based on a
    # single imputation draw. Compare independent and common rank couplings.
    rng=np.random.default_rng(seed+field)
    combined=np.repeat((base+.5/16),len(q),axis=0)
    axes=np.empty_like(combined)
    for i in range(len(q)):
        axes[i]=rng.permutation(base.ravel())+rng.random()/16
    median=draw(p,np.full((len(q),1),.5))[:,0]
    return median,draw(p,axes),draw(p,combined),draw(uncond,axes),p,classes,bounds


def predict_fold(raw,levels,peer,group,y,t,q,seed):
    assert not np.isin(group[t],group[q]).any()
    base=features(raw,levels,peer)
    control=boost().fit(base[t],y[t])
    clean=t[np.isfinite(raw[t,-5:]).all(1)]
    complete=boost().fit(base[clean],y[clean])
    variants=[np.repeat(raw[q,None,:],width,axis=1) for width in (1,16,16,16)]
    check=[]
    for j in range(5):
        field=raw.shape[1]-5+j
        missing=~np.isfinite(raw[q,field])
        # Measure the imputation model on real observed values with the same
        # billing column hidden. Use a held subsample to bound compute.
        observed=np.flatnonzero(~missing)[::5]
        selected=np.r_[np.flatnonzero(missing),observed]
        examples=q[selected]
        median,independent,shared,unconditional,p,classes,bounds=samples_for_field(raw,levels,peer,t,examples,j,seed)
        for k,value in enumerate((median[:,None],independent,shared,unconditional)):
            variants[k][selected[:missing.sum()],:,field]=value[:missing.sum()]
        actual=raw[q[observed],field]
        value=np.where(actual>0,1+np.searchsorted(bounds,actual,side='right'),0)
        hit=(value[:,None]==classes[None,:])
        exact=(p[missing.sum():]*hit).sum(1)
        logloss=-np.log(exact.clip(.001,1)).mean()
        zero_correct=((median[missing.sum():]==0)==(actual==0)).mean()
        check.append(dict(masked_observed=len(observed),bin_log_loss=float(logloss),zero_correct=float(zero_correct)))
    predictions=[control.predict_proba(base[q])[:,1]]
    for table in variants:
        keep=np.broadcast_to(np.isfinite(raw[q])[:,None,:],table.shape)
        expected=np.broadcast_to(raw[q,None,:],table.shape)
        np.testing.assert_array_equal(table[keep],expected[keep])
        assert np.isfinite(table[:,:,-5:]).all()
        xx=features(table.reshape(-1,raw.shape[1]),levels,peer[np.repeat(q,table.shape[1])])
        predictions.append(complete.predict_proba(xx)[:,1].reshape(len(q),table.shape[1]).mean(1))
    return np.column_stack(predictions),check


def run():
    ids,y,parent,known,later,common,quiet,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId)
    groups=frame.PassengerId.str[:4].astype(int).to_numpy()
    raw,levels=manifest(frame)
    peer=matrices(frame)[-1]
    missing=~np.isfinite(raw[:,-5:])
    eligible=missing.any(1)
    early=~np.isin(groups[:n],np.unique(groups[:n][later]))
    wrong=parent[:n]!=y
    scopes=dict(all=known,common=known&common[:n],persistent=known&quiet[:n],late=later,
                 multiple_missing=known&(missing[:n].sum(1)>1))
    def stats(v):
        return {name:count(v[:n],mask,wrong) for name,mask in scopes.items()}|{'test':int(v[n:].sum())}
    results={}
    flags=[]
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        fold=groups*4//(groups.max()+1) if tag=='contiguous' else allocation(groups,tag,4)
        p=np.full((len(ids),len(MODES)),np.nan)
        diagnostic=[]
        for k in range(4):
            t=np.flatnonzero(early&(fold[:n]!=k))
            q=np.flatnonzero(eligible&(fold==k))
            p[q],check=predict_fold(raw,levels,peer,groups,y,t,q,12841+k)
            diagnostic.append(check)
        assert np.isfinite(p[eligible]).all()
        native,median,conditional,shared,placebo=((p>=.5)!=parent[:,None]).T
        choices=dict(conditional=eligible&conditional, unique=eligible&conditional&~native&~placebo,
                     confirmed=eligible&conditional&shared&~native&~placebo,
                     integration_only=eligible&conditional&shared&~median&~native&~placebo)
        flags.append(choices)
        valid=known&eligible[:n]
        results[tag]=dict(actions={name:stats(mask) for name,mask in choices.items()},
             correct=dict(zip(MODES,((p[:n][valid]>=.5)==y[valid,None]).sum(0).tolist(),strict=True)),
             masked_observed_diagnostics=diagnostic)
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,p=p,**choices)
    rules={name:np.stack([r[name] for r in flags]).sum(0)>=2 for name in flags[0]}
    results['repeated']={name:stats(flag) for name,flag in rules.items()}
    np.savez_compressed(OUT/'actions.npz',ids=ids,y=y,parent=parent,**rules)
    REPORT.write_text(json.dumps(dict(reference=59199611,modes=MODES,eligible=stats(eligible),results=results,
        method='Hide one charge column at a time and learn a categorical conditional distribution over zero '
               'and quantile bands of observed positive amounts using other earlier orders. Integrate '
               'passenger predictions over 16 matched quantile draws or over their shared-rank coupling. '
               'Compare one median, marginal amount distributions, and models with native missing fields. '
               'Diagnostics hold out observed amounts in bookings with another missing charge. '
               'Never read transport labels of query or reserved late orders in estimation.'),
        indent=2)+'\n')
    print(results['repeated'])
    for tag in TAGS:print(tag,results[tag]['correct'])


if __name__=='__main__':
    with threadpool_limits(1):
        run()
