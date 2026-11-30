"""Reconcile independently fitted age/sleep and whole-receipt conditionals into one normalized joint model."""
import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from broad_repair_frontier_n30 import OUT as FRONTIER
from four_tied_releases_n30 import data
from route_consensus_age_receipt_n30 import membership

OUT=ART/'nov30_reconcile_age_sleep_receipt_conditionals'
REPORT=ROOT/'reports/nov23_matched_learning_curve/reconcile_age_sleep_receipt_conditionals_n30.json'
NAMES=['independent','receipt_given_stage','stage_given_receipt','balanced','direct']


def normalize(table,axis):
    return table/table.sum(axis=axis,keepdims=True)


def reconcile(forward, reverse, margin_a, margin_r):
    table=np.sqrt(forward*reverse)
    # Iteratively project the geometric mean of the two directed tables onto
    # the two separately estimated marginal distributions.
    for _ in range(160):
        table=normalize(table,2)*margin_a[:,:,None]
        table=normalize(table,1)*margin_r[:,None,:]
        if np.max(np.abs(table.sum(2)-margin_a))<2.e-7:
            break
    np.testing.assert_allclose(table.sum(2),margin_a,atol=2.e-7)
    np.testing.assert_allclose(table.sum(1),margin_r,atol=2.e-7)
    return table


def dist(train_x, labels, query, width):
    model=ExtraTreesClassifier(n_estimators=36,min_samples_leaf=18,max_features=.85,
                               random_state=63191,n_jobs=1)
    model.fit(train_x,labels)
    out=np.zeros((len(query),width))
    out[:,model.classes_]=model.predict_proba(query)
    prior=np.bincount(labels,minlength=width)+.5
    return .965*out+.035*prior/prior.sum()


def encodings(frame):
    fields=frame[['HomePlanet','Destination','VIP']].astype('string').fillna('?')
    ctx=pd.get_dummies(fields,dtype=float).to_numpy()
    labels=np.unique(ctx,axis=0,return_inverse=True)[1]
    sleep=pd.Categorical(frame.CryoSleep.astype('string').fillna('?'),
                         categories=['False','True','?']).codes.astype(int)
    assert (sleep>=0).all()
    age=frame.Age.to_numpy()
    stage=np.where(np.isfinite(age),np.digitize(age,[13,18,26,36,50,65])+1,0)
    a=3*stage+sleep
    fees=frame[FEES].to_numpy()
    logfees=np.log1p(np.nan_to_num(fees))
    spend=np.c_[logfees,np.isnan(fees).astype(float)*2.]
    return ctx,labels,a,spend,fees


def fit(inputs,y,t,q,g):
    assert not np.isin(g[t],g[q]).any()
    context,c,a,spend,fees=inputs
    ca=np.unique(context,axis=0)
    is_paid=(fees>0).any(1)
    # Reserve separate atoms for intact zero receipts and receipts with zero visible spend and missing entries.
    proto=KMeans(n_clusters=16,n_init=3,random_state=63211).fit(spend[t[is_paid[t]]])
    r=np.where(is_paid,2+proto.predict(spend),np.isnan(fees).any(1).astype(int))
    ma,mr=24,18
    ah=np.eye(ma)[a]
    rh=np.eye(mr)[r]
    outcome=y[t].astype(int)
    train=np.c_[context[t],outcome]
    cy=np.c_[np.tile(ca,(2,1)),np.repeat([0,1],len(ca))]
    nc=len(cy)
    marg_a=dist(train,a[t],cy,ma)
    marg_r=dist(train,r[t],cy,mr)
    rgivena=dist(np.c_[train,ah[t]],r[t],np.c_[np.repeat(cy,ma,axis=0),np.tile(np.eye(ma),(nc,1))],mr).reshape(nc,ma,mr)
    agivenr=dist(np.c_[train,rh[t]],a[t],np.c_[np.repeat(cy,mr,axis=0),np.tile(np.eye(mr),(nc,1))],ma).reshape(nc,mr,ma)
    forward=marg_a[:,:,None]*rgivena
    reverse=marg_r[:,None,:]*agivenr.transpose(0,2,1)
    independent=marg_a[:,:,None]*marg_r[:,None,:]
    balanced=reconcile(forward,reverse,marg_a,marg_r)
    prior=dist(context[t],outcome,ca,2)
    class_odds=np.log(prior[c[q],1])-np.log(prior[c[q],0])
    scores=[]
    for joint in (independent,forward,reverse,balanced):
        np.testing.assert_allclose(joint.sum((1,2)),1.)
        observed=joint[:,a[q],r[q]].T
        row=np.arange(len(q))
        scores.append(class_odds+np.log(observed[row,c[q]+len(ca)])-np.log(observed[row,c[q]]))
    # Directly classify outcome using the same discretized representation and registration context.
    x=np.c_[context,ah,rh]
    scores.append(tree().set_params(n_jobs=1).fit(x[t],y[t]).predict(x[q],raw_score=True))
    return np.column_stack(scores)


def proposals(raw,parent,conf):
    marginal,forward,reverse,balanced,direct=(raw*np.where(parent,-1.,1.)[:,None]).T
    dual=(forward>0)&(reverse>0)
    return dict(joint=balanced>0,both_orders=dual&(balanced>0),
                join_adds_evidence=dual&(balanced>0)&(marginal<=0),
                above_margin=dual&(balanced>0)&(balanced-marginal>conf),
                above_direct=dual&(balanced>0)&(marginal<=0)&(direct<=0))


def run():
    f,y,g,ids,folds,conf,base,masks,_,same=data()
    n=len(y);gr=f.PassengerId.str[:4].to_numpy()
    x=encodings(f)
    b=base['random']
    agree=same['random']&same['ordered']&(b==base['ordered'])
    with np.load(FRONTIER/'aligned.npz') as z:
        for key,v in [('ids',ids),('y',y),('b',b)]:np.testing.assert_array_equal(z[key],v)
        untouched=z['scope']&~z['any']
    assert (untouched[:n]&(b[:n]!=y)).sum()==483
    fees=f[FEES].gt(0).to_numpy()
    zero=~fees.any(1)&b
    mixed=fees[:,[0,3,4]].any(1)&fees[:,[1,2]].any(1)&~b
    extra=np.empty(n,int)
    seed=30617
    for k,(_,h) in enumerate(GroupKFold(8,shuffle=True,random_state=seed).split(g,groups=g)):
        extra[h]=k
    OUT.mkdir(exist_ok=True)
    votes={};report={}
    packet=dict(ids=ids,y=y,untouched=untouched,eligible=agree,incumbent=b,names=np.array(NAMES))
    def measure(v):
        zones=dict(all=masks['random']['all'],later=masks['random']['new_orders'],unreached=untouched[:n],
                   zero_unreached=untouched[:n]&zero[:n],mixed_unreached=untouched[:n]&mixed[:n])
        return dict(**{key:count(v[:n],mask,b[:n]!=y) for key,mask in zones.items()},
                    test=int(v[n:].sum()),untouched_test=int((v[n:]&untouched[n:]).sum()))
    for tag,fold in {**folds,str(seed):extra}.items():
        test_fold=membership(gr[n:],tag,g,fold)
        s=np.full((len(ids),len(NAMES)),np.nan)
        for k in range(8):
            t=np.flatnonzero(fold!=k)
            q=np.r_[np.flatnonzero(fold==k),n+np.flatnonzero(test_fold==k)]
            path=OUT/f'{tag}_{k}.npz'
            if not path.exists():
                raw=fit(x,y,t,q,gr)
                np.savez_compressed(path,t=t,labels=y[t],ids=ids[q],scores=raw)
            with np.load(path) as z:
                for key,v in [('ids',ids[q]),('t',t),('labels',y[t])]:np.testing.assert_array_equal(z[key],v)
                s[q]=z['scores']
        assert np.isfinite(s).all()
        votes[tag]={k:v&agree for k,v in proposals(s,b,conf).items()}
        report[tag]=dict(rows={k:measure(v) for k,v in votes[tag].items()},
                         log_loss=dict(zip(NAMES,(np.logaddexp(0,s[:n])-y[:,None]*s[:n]).mean(0).tolist(),strict=True)))
        packet[tag]=s
        print(tag,report[tag]['log_loss'],[(k,v['all'],v['unreached']) for k,v in report[tag]['rows'].items()],flush=True)
    repeated={k:np.stack([v[k] for v in votes.values()]).sum(0)>=2 for k in votes['random']}
    report['two_of_three']={k:measure(v) for k,v in repeated.items()}
    report['method']=('Form an age-stage and observed sleep state, and represent the whole receipt by 16 positive '
                      'profiles learned on the training fold and two no-positive states. Fit separate multiclass '
                      'probability forests for stage given receipt, receipt given stage, and both marginals given '
                      'origin, destination, VIP and outcome. Reconcile the two directed tables by iterative proportional '
                      'fitting of their geometric mean to the two learned marginals. Compare both directions, their '
                      'independence and a direct classifier on the same encoding. No cabin, name, companion or test '
                      'labels enter. Numerical checks enforce both marginal constraints for every context. Three '
                      'booking-held predictions for each train and test passenger. The 483-error region was chosen historically.')
    np.savez_compressed(OUT/'aligned.npz',**packet)
    with np.load(OUT/'aligned.npz') as z:
        for k,v in packet.items():np.testing.assert_array_equal(z[k],v)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print('two_of_three',report['two_of_three'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
