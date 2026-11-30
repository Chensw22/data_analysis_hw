"""Learn which predictor wins head-to-head disagreements, on bookings withheld by every predictor."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from compare_transformer_and_boosted_pairs_n30 import BOOST, NEURAL, TAGS
from route_consensus_age_receipt_n30 import membership

OUT=ART/'nov30_learn_model_disputes'
REPORT=ROOT/'reports/nov23_matched_learning_curve/learn_model_disputes_n30.json'
EXPERTS=['tabicl','boost','boost_pair_evidence','age_sleep_receipt','dependence_tree','cabin_segmentation']


def folds(tag, ids, y, group):
    idx=pd.Index(ids);n=len(y)
    with np.load(ART/'nov30_average_manifest_dependence_trees'/f'{tag}.npz') as a, np.load(
            ART/'nov30_posterior_cabin_segments'/f'{tag}.npz') as b:
        for z in (a,b):
            np.testing.assert_array_equal(ids,z['ids']);np.testing.assert_array_equal(y,z['y'])
        tree=a['raw'][:,2];partition=a['fold'];cabin=b['scores'].mean(0)[:,3]
    for k in range(8):
        with np.load(NEURAL/f'pred_{tag}_{k}.npz') as a,np.load(BOOST/f'{tag}_{k}.npz') as b,np.load(
                ART/'nov30_reconcile_age_sleep_receipt_conditionals'/f'{tag}_{k}.npz') as c:
            for z in (a,c):np.testing.assert_array_equal(z['ids'],b['ids'])
            q=idx.get_indexer(b['ids']);t=b['t']
            np.testing.assert_array_equal(t,np.flatnonzero(partition!=k))
            np.testing.assert_array_equal(c['t'],t);np.testing.assert_array_equal(c['labels'],y[t])
            np.testing.assert_array_equal(b['labels'],y[t]);np.testing.assert_array_equal(a['y'],y[a['support']])
            assert np.isin(a['support'],t).all() and not np.isin(group[q],group[t]).any() and (q>=0).all()
            np.testing.assert_array_equal(q[q<n],np.flatnonzero(partition==k))
            s=np.c_[logit(a['scores'][:,0].clip(.001,.999)),b['scores'][:,[0,2]],c['scores'][:,3],tree[q],cabin[q]]
            assert np.isfinite(s).all()
            yield q,s.clip(-7.,7.)


def inputs():
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    g=f.PassengerId.str[:4];paid=f[FEES].gt(0).to_numpy()
    ctx=np.c_[paid[:,[1,2]].any(1),paid[:,[0,3,4]].any(1),f.HomePlanet.eq('Earth'),
              f.CryoSleep.eq(True),g.map(g.value_counts()).gt(1),f.Age.lt(13),f.Cabin.isna()]
    with np.load(NEURAL/'reference.npz') as z:
        ids=z['ids'];y=z['y'];parent=z['incumbent'];eligible=z['eligible'];conf=z['conf']
        masks={k:z[k] for k in ('all','later','persistent')}
    np.testing.assert_array_equal(ids,f.PassengerId.to_numpy(str))
    with np.load(ART/'nov30_remaining_error_sources/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
        unresolved=z['still_unrecovered']
    masks['last435']=unresolved[:len(y)]
    assert ((parent[:len(y)]!=y)&masks['last435']).sum()==435
    return ids,y,parent,eligible,conf,masks,unresolved,g.to_numpy(),ctx.astype(float)


def held_calibration(local,group,n,seed):
    parts=np.empty(len(local),int)
    for j,(_,h) in enumerate(GroupKFold(4,shuffle=True,random_state=seed).split(local,groups=group[:len(local)])):
        parts[h]=j
    test=membership(group[len(local):],str(seed),group[:len(local)],parts)%4
    where=np.r_[parts,test]
    for j in range(4):
        t=np.flatnonzero(parts!=j);q=np.flatnonzero(where==j)
        assert not np.isin(group[t],group[q]).any()
        yield t,q


def duel_design(s,ctx):
    # Index both sides by predictor identity. Positive orientation always denotes
    # the expert voting transported, regardless of its position in the list.
    i,j=np.triu_indices(s.shape[1],1)
    row,k=np.nonzero((s[:,i]>=0)!=(s[:,j]>=0))
    pos=np.where(s[row,i[k]]>=0,i[k],j[k]);neg=np.where(s[row,i[k]]<0,i[k],j[k])
    eye=np.eye(s.shape[1]);plus=eye[pos];minus=eye[neg]
    win_margin=s[row,pos,None];lose_margin=-s[row,neg,None]
    ties=np.eye(len(i))[k]
    common=np.c_[plus-minus,plus*win_margin-minus*lose_margin,ties,
                 np.mean(s[row]>=0,axis=1)-.5,s[row].mean(1)]
    contextual=np.c_[common,ctx[row],((plus-minus)[:,:,None]*ctx[row,None,:]).reshape(len(row),-1)]
    return row,common,contextual


def calibrate(s,ctx,y,cal,query):
    ordinary=LogisticRegression(C=.3,max_iter=300).fit(s[cal],y[cal]).decision_function(s[query])
    row,common,contextual=duel_design(s,ctx)
    num=np.bincount(row,minlength=len(s));train=np.isin(row,cal);test=np.isin(row,query)
    # Each ambiguous passenger carries total weight one, whether there are five
    # or nine disagreeing pairs. The shared row target is never treated as independent.
    weight=1/num[row[train]]
    preds=[]
    for matrix in (common,contextual):
        model=LogisticRegression(C=.3,max_iter=300).fit(matrix[train],y[row[train]],sample_weight=weight)
        val=model.decision_function(matrix[test])
        total=np.bincount(row[test],weights=val,minlength=len(s))[query]
        preds.append(np.divide(total,num[query],out=ordinary.copy(),where=num[query]>0))
    return np.c_[ordinary,*preds,num[query]]


def run():
    ids,y,b,elig,conf,masks,unresolved,g,ctx=inputs();n=len(y)
    OUT.mkdir(exist_ok=True);votes={};performance={}
    for tag in TAGS:
        raw=np.full((len(ids),4),np.nan)
        for q,s in folds(tag,ids,y,g):
            local=q[q<n];np.testing.assert_array_equal(q[:len(local)],local)
            for cal,h in held_calibration(local,g[q],n,78143):
                raw[q[h]]=calibrate(s,ctx[q],y[local],cal,h)
        assert np.isfinite(raw).all()
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=raw)
        ordinary,global_duel,custom=(raw[:,:3]*np.where(b,-1.,1.)[:,None]).T
        disputed=raw[:,3]>0
        performance[tag]=dict(people=int(disputed[:n].sum()),
             accuracy=((raw[:n,:3][disputed[:n]]>=0)==y[disputed[:n],None]).mean(0).tolist())
        rules=dict(duel=custom>0,agree=(custom>0)&(global_duel>0),reverse_stack=(custom>0)&(ordinary<=0),
                   confirm_reversal=(global_duel>0)&(custom>0)&(ordinary<=0),
                   incremental=(custom>0)&(np.minimum(custom,global_duel)-ordinary>conf),
                   context_only=(global_duel<=0)&(custom>0))
        votes[tag]={k:elig&disputed&v for k,v in rules.items()}
    banks=list(votes.values())
    votes['majority']={k:np.stack([v[k] for v in banks]).sum(0)>=2 for k in banks[0]}
    def measure(v):
        return dict(**{k:count(v[:n],m,y!=b[:n]) for k,m in masks.items()},test=int(v[n:].sum()),
                    unresolved_test=int((v[n:]&unresolved[n:]).sum()))
    report={tag:{k:measure(v) for k,v in plans.items()} for tag,plans in votes.items()}
    report.update(experts=EXPERTS,disputed_accuracy=performance,method='For six experts, calibrate opposite-label pairs using '
                  'only bookings withheld by all six. Fit a global and a passenger-context-dependent measure of which '
                  'expert is more reliable when they disagree. An ordinary logistic stack is the matched control.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(performance,report['majority'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
