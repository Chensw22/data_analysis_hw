"""Estimate class-conditional density errors by discriminating authentic from generated manifests."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count,tree
from average_manifest_dependence_trees_n30 import fields
from crossfit_pairwise_manifest_evidence_n30 import OUT as FOLDS
from learn_model_disputes_n30 import inputs
from tabicl_pair_evidence_n30 import TAGS

OUT=ART/'nov30_correct_simulated_manifest_density'
REPORT=ROOT/'reports/nov23_matched_learning_curve/correct_simulated_manifest_density_n30.json'


def histories(x,sizes,parents):
    code=np.zeros(len(x),np.int64)
    for p in parents:
        code=code*sizes[p]+x[:,p]
        yield code


def train_chain(x,sizes,order):
    chain=[]
    for j,field in enumerate(order):
        width=sizes[field]
        parents=order[max(0,j-4):j][::-1]
        base=np.bincount(x[:,field],minlength=width)+.5
        tables=[]
        for code in histories(x,sizes,parents):
            keys,inverse=np.unique(code,return_inverse=True)
            ct=np.bincount(inverse*width+x[:,field],minlength=len(keys)*width).reshape(-1,width)
            tables.append((keys,ct))
        chain.append((field,parents,base/base.sum(),tables))
    return chain


def condition(x,sizes,parents,base,tables):
    prob=np.broadcast_to(base,(len(x),len(base))).copy()
    for code,(keys,ct) in zip(histories(x,sizes,parents),tables,strict=True):
        ix=np.minimum(len(keys)-1,np.searchsorted(keys,code))
        found=keys[ix]==code
        v=ct[ix[found]]
        prob[found]=(v+12*prob[found])/(v.sum(1)[:,None]+12.)
    return prob


def evaluate(chain,sizes,x,rng=None):
    lp=np.zeros(len(x))
    for field,parents,base,tables in chain:
        p=condition(x,sizes,parents,base,tables)
        if rng is not None:
            cdf=p.cumsum(1);cdf[:,-1]=1.
            x[:,field]=(rng.random(len(x))[:,None]>cdf).sum(1)
        lp+=np.log(p[np.arange(len(x)),x[:,field]])
    return lp


def sample(chains,sizes,length,rng):
    assignments=rng.integers(len(chains),size=length)
    x=np.zeros((length,len(sizes)),dtype=int)
    for j,chain in enumerate(chains):
        selected=assignments==j;part=x[selected]
        evaluate(chain,sizes,part,rng);x[selected]=part
    return x


def fit(x,sizes,g,y,t,q,orders):
    assert not np.isin(g[t],g[q]).any()
    inner=[t[h] for _,h in GroupKFold(3,shuffle=True,random_state=41981).split(t,groups=g[t])]
    reps=[];details=[]
    for j in range(3):
        grow,train,cal=inner[j],inner[(j+1)%3],inner[(j+2)%3]
        rng=np.random.default_rng(19531+j)
        classes=[];quality=[]
        for label in (False,True):
            learn=grow[y[grow]==label];verify=cal[y[cal]==label];real=train[y[train]==label]
            chains=[train_chain(x[learn],sizes,order) for order in orders]
            logp=logsumexp(np.stack([evaluate(c,sizes,x[q]) for c in chains]),axis=0)-np.log(len(chains))
            fake=sample(chains,sizes,len(real),rng)
            check=sample(chains,sizes,len(verify),rng)
            detector=tree().set_params(n_estimators=90,num_leaves=9,min_child_samples=30)
            detector.fit(np.vstack([x[real],fake]),np.repeat([1,0],len(real)),
                         categorical_feature=list(range(x.shape[1])))
            critic=detector.predict(np.vstack([x[verify],check,x[q]]),raw_score=True)
            labels=np.repeat([1,0],len(verify))
            h=2*len(verify)
            calibration=LogisticRegression(C=1.).fit(critic[:h,None],labels)
            correction=calibration.decision_function(critic[h:,None])
            classes.append(np.c_[logp+np.log(len(learn)/len(grow)),correction,critic[h:]])
            quality.append(np.mean((critic[:h]>=0)==labels))
        base,delta,raw=(classes[1]-classes[0]).T
        reps.append(np.column_stack([base,base+delta,base+raw,delta]))
        details.append(quality)
    return np.stack(reps),np.asarray(details)


def run():
    ids,y,b,eligible,margin,masks,unresolved,g,_=inputs();idx=pd.Index(ids);n=len(y)
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(f.PassengerId.to_numpy(str),ids)
    x=fields(f).astype(int);sizes=x.max(0)+1
    rng=np.random.default_rng(37019);forward=np.arange(x.shape[1]);other=rng.permutation(len(forward))
    orders=[forward,forward[::-1],other,other[::-1]]
    OUT.mkdir(exist_ok=True);votes={};metrics={}
    for tag in TAGS:
        scores=np.full((3,len(ids),4),np.nan);quality=[]
        for k in range(8):
            with np.load(FOLDS/f'{tag}_{k}.npz') as z:
                q=idx.get_indexer(z['ids']);t=z['t']
                np.testing.assert_array_equal(z['labels'],y[t])
                assert (q>=0).all() and np.isnan(scores[:,q]).all()
            path=OUT/f'{tag}_{k}.npz'
            if not path.exists():
                s,acc=fit(x,sizes,g,y,t,q,orders)
                np.savez_compressed(path,ids=ids[q],t=t,labels=y[t],scores=s,check=acc)
            with np.load(path) as z:
                for name,v in [('ids',ids[q]),('t',t),('labels',y[t])]:np.testing.assert_array_equal(z[name],v)
                scores[:,q]=z['scores'];quality.append(z['check'])
        assert np.isfinite(scores).all()
        avg=scores.mean(0)
        metrics[tag]=dict(class_accuracy=((avg[:n,:3]>=0)==y[:,None]).mean(0).tolist(),
                          real_generated_accuracy=np.mean(quality,axis=(0,1)).tolist())
        signed=scores*np.where(b,-1.,1.)[None,:,None]
        base,corrected,raw,delta=signed.mean(0).T
        rules=dict(corrected=corrected>0,critic_reverse=(corrected>0)&(base<=0),
                   raw_confirms=(corrected>0)&(raw>0)&(base<=0),
                   critic_adds=(corrected>0)&(delta>margin),each_confirms=((signed[:,:,1]>0)&(signed[:,:,0]<=0)).sum(0)>=2)
        votes[tag]={k:v&eligible for k,v in rules.items()}
    banks=list(votes.values());votes['majority']={k:np.stack([v[k] for v in banks]).sum(0)>=2 for k in banks[0]}
    def measure(v):
        return dict(**{k:count(v[:n],mask,y!=b[:n]) for k,mask in masks.items()},test=int(v[n:].sum()),
                    last435_test=int((v&unresolved)[n:].sum()))
    report={tag:{k:measure(v) for k,v in plans.items()} for tag,plans in votes.items()}
    report.update(diagnostics=metrics,method='Three disjoint inner booking sets estimate the two class-conditional densities, '
                  'train real-vs-synthetic discriminators, then calibrate density-ratio corrections respectively. '
                  'Sum the log relative realism with the original class log odds. Outer queries enter none of the three fits.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n');print(metrics,report['majority'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
