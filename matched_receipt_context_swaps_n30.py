"""Estimate class-dependent receipt/context association by comparing matched pairs with exchanged receipts."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from audit_shared_failure_directions_n29 import test_consensus
from paired_view_interactions_n28 import matrices
from remaining_shared_misses_after_panels_n29 import repeated_objections
from three_tied_releases_n30 import data

OUT=ART/'nov30_matched_receipt_context_swaps'


def design(frame):
    reg,_,cabin,party=matrices(frame)
    context=np.c_[reg,cabin,party]
    values=frame[FEES].fillna(0).to_numpy()
    top=values.argmax(1)
    amount=values.max(1)
    service=np.where(amount>0,top,-1)
    cells=(service+1)*5+np.digitize(amount,[400,850,1600,3500])
    total=values.sum(1)
    bill=np.c_[np.log1p(values),values>0,values/np.maximum(total[:,None],1),frame[FEES].isna()]
    return context,bill,cells,service


def matched_slope(cx,bill,groups,cell,rows,seed):
    rng=np.random.default_rng(seed)
    left,right=[],[]
    for s in np.unique(cell[rows]):
        bank=rows[cell[rows]==s]
        for _ in range(4):
            anchor=rng.permutation(bank)
            a,b=anchor[::2][:len(bank)//2],anchor[1::2]
            take=groups[a]!=groups[b]
            left.extend(a[take]);right.extend(b[take])
    left,right=np.asarray(left),np.asarray(right)
    # In a two-by-two swap both main effects cancel; the observed pairing differs
    # from the crossed one by precisely the product of the two within-pair contrasts.
    dc=cx[left]-cx[right];db=bill[left]-bill[right]
    x=(dc[:,:,None]*db[:,None,:]).reshape(len(dc),-1)
    def solve(y):
        def objective(w):
            score=x@w
            return np.logaddexp(0,-score*y).mean()+.06*(w@w),x.T@(-y*expit(-score*y))/len(x)+.12*w
        opt=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':100})
        if not opt.success:raise RuntimeError(opt.message)
        return opt.x.reshape(cx.shape[1],bill.shape[1])
    return [solve(np.ones(len(x))),solve(rng.choice([-1.,1.],len(x)))]


def ratio(cx,bill,w,ref,q):
    # Fit the two scaling factors so the association preserves both observed
    # margins in this reference population. Extend both to each held-out record.
    h=(cx[ref]@w@bill[ref].T).clip(-9,9)
    norm=np.log(len(ref))
    b=np.zeros(len(ref))
    for _ in range(80):
        a=norm-logsumexp(h+b[None,:],axis=1)
        nb=norm-logsumexp(h+a[:,None],axis=0)
        if np.max(abs(nb-b))<1e-6:
            b=nb;break
        b=nb
    a=norm-logsumexp(h+b[None,:],axis=1)
    left=(cx[q]@w@bill[ref].T).clip(-9,9)
    right=(cx[ref]@w@bill[q].T).clip(-9,9)
    direct=np.einsum('ij,ij->i',cx[q]@w,bill[q]).clip(-9,9)
    return direct+2*norm-logsumexp(left+b,axis=1)-logsumexp(right+a[:,None],axis=0)


def fit(cx,bill,cell,groups,y,t,q):
    def scale(x):
        return ((x-x[t].mean(0))/x[t].std(0).clip(.25)).clip(-4,4)
    cx,bill=scale(cx),scale(bill)
    dummy=np.eye(30)[cell]
    def classifier(x):
        return tree().fit(x[t],y[t]).predict(x[q],raw_score=True)
    p_context=classifier(np.c_[cx,dummy]);p_bill=classifier(np.c_[bill,dummy])
    direct=classifier(np.c_[cx,bill,dummy])
    numer=np.bincount(cell[t],weights=y[t],minlength=30)
    denom=np.bincount(cell[t],minlength=30)
    prior=np.log((numer+2)/(denom-numer+2))
    independent=p_context+p_bill-prior[cell[q]]
    logratio=np.zeros((len(q),2,2))
    support=np.full(len(q),len(t))
    for label in (False,True):
        bank=t[y[t]==label]
        slopes=matched_slope(cx,bill,groups,cell,bank,31059+label)
        rng=np.random.default_rng(31067+label)
        for s in np.unique(cell[q]):
            which=np.flatnonzero(cell[q]==s);ref=bank[cell[bank]==s]
            support[which]=np.minimum(support[which],len(ref))
            if len(ref)<8:continue
            if len(ref)>96:ref=rng.choice(ref,96,replace=False)
            for j,w in enumerate(slopes):
                logratio[which,int(label),j]=ratio(cx,bill,w,ref,q[which])
    lift=logratio[:,1]-logratio[:,0]
    return np.c_[independent,direct,independent+lift[:,0],independent+lift[:,1],support]


def rules(raw,b,conf):
    ordinary,tree_score,real,sham=raw[:,:4].T*np.where(b,-1.,1.)
    use=raw[:,4]>=8
    move=real-ordinary
    return {name:flag&use for name,flag in dict(joint=real>0,
              crossing=(real>0)&(ordinary<=0),over_random=(real>0)&(sham<=0)&(ordinary<=0),
              added=(real>0)&(move>conf),confirmed_by_tree=(real>0)&(move>conf)&(tree_score>0),
              controls_prefer_parent=(real>0)&(move>conf)&(tree_score<=0)&(sham<=0)).items()}


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same=data();n=len(y)
    cx,bill,cell,svc=design(f);paid=svc>=0
    groups=f.PassengerId.str[:4].to_numpy()
    core,rep=repeated_objections(f,y,ids,folds,conf,base,masks,solo,same)
    quiet=core&~rep.any(1)
    hard=test_consensus(f,y,ids)
    OUT.mkdir(exist_ok=True)
    report=dict(method='Same-outcome passenger pairs in different orders match on the largest service and its amount band. Fit a bilinear score to recognize the original assignment versus exchanging their bills. Normalize each class-specific coupling to both donor margins before estimating held passenger odds. A random pairing-sign control uses identical pairs and regularization. Primary endpoint: recovered incumbently incorrect and harmed incumbently correct decisions on held whole orders.',splits={})
    for tag,fold in folds.items():
        scores=np.zeros((len(ids),5))
        for k in range(9):
            t=np.flatnonzero((fold!=k)&paid[:n])
            q=np.flatnonzero((fold==k)&paid[:n]) if k<8 else n+np.flatnonzero(paid[n:])
            assert not np.isin(groups[t],groups[q]).any()
            path=OUT/(f'{tag}_{k}.npz' if k<8 else 'test.npz')
            if not path.exists():
                np.savez_compressed(path,t=t,ids=ids[q],labels=y[t],scores=fit(cx,bill,cell,groups,y,t,q))
            with np.load(path) as z:
                for key,v in [('t',t),('ids',ids[q]),('labels',y[t])]:np.testing.assert_array_equal(z[key],v)
                scores[q]=z['scores']
        b=base[tag];rows={}
        for key,choice in rules(scores,b,conf).items():
            rows[key]={}
            for code,domain in dict(paying=paid,personal=np.isin(svc,[0,3,4]),retail=np.isin(svc,[1,2])).items():
                flag=choice&domain&same[tag]
                row={s:count(flag[:n],m,b[:n]!=y) for s,m in dict(masks[tag],unreached=quiet).items()}
                row['test']=int(flag[n:].sum());row['hard_test']=int((flag[n:]&hard).sum())
                rows[key][code]=row
        report['splits'][tag]=rows
        print(tag,[(k,v['paying']['all'],v['personal']['unreached'],v['paying']['test']) for k,v in rows.items()],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/matched_receipt_context_swaps_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
