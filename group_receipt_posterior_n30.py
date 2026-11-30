"""Update the inferred booking type from the observed receipts of other passengers."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from joint_split_search_n30 import OUT as SEARCH
from locate_unrecovered_passengers_n30 import inventory
from paired_view_interactions_n28 import matrices
from three_tied_releases_n30 import data

OUT=ART/'nov30_group_receipt_posterior'
REPORT=ROOT/'reports/nov23_matched_learning_curve/group_receipt_posterior_n30.json'
STATES=6


def fields(f):
    cabin=f.Cabin.str.split('/',expand=True)
    fees=f[FEES].to_numpy()
    raw=np.nan_to_num(fees)
    amount=raw.max(1)
    top=np.where(amount>0,1+raw.argmax(1),0)
    family=(raw[:,[1,2]]>0).any(1).astype(int)+2*(raw[:,[0,3,4]]>0).any(1).astype(int)
    age=np.where(f.Age.notna(),np.digitize(f.Age,[6,13,18,30,50,65]),-1)
    cat=lambda a:pd.Series(a).astype('string').fillna('?')
    reg=[cat(f.HomePlanet)+'/'+cat(f.Destination),cat(f.CryoSleep)+'/'+cat(age),cat(cabin[0])+'/'+cat(cabin[2]),cat(f.VIP)]
    bill=[top*4+family,np.digitize(amount,[1,400,800,1350,2500]),np.isnan(fees).sum(1).clip(0,2)]
    x=np.column_stack([pd.factorize(v,sort=True)[0] for v in [*reg,*bill]])
    return x,len(reg),family


def group_sum(row,code,size):
    a=np.zeros((size,row.shape[1]))
    np.add.at(a,code,row)
    return a


def learn(x,y,g,t):
    _,code=np.unique(g[t],return_inverse=True)
    label=y[t].astype(int)
    size=code.max()+1
    weight=np.random.default_rng(38933).dirichlet(.3*np.ones(STATES),size)
    for _ in range(35):
        prior=(weight.sum(0)+1)/(size+STATES)
        r=weight[code]
        totals=group_sum(r,label,2)+2
        cls=np.log(totals/totals.sum(0))
        own=cls[label].copy()
        params=[]
        for col in x.T:
            ncat=col.max()+1
            cell=label*ncat+col[t]
            counts=group_sum(r,cell,2*ncat).reshape(2,ncat,STATES)
            # Global outcome-specific smoothing for rare categories in individual booking types.
            background=(counts.sum(2)+.5)
            background/=background.sum(1,keepdims=True)
            counts+=12*background[:,:,None]
            prob=np.log(counts/counts.sum(1,keepdims=True))
            own+=prob[label,col[t]]
            params.append(prob)
        weight=softmax(np.log(prior)+group_sum(own,code,size),axis=1)
    return np.log(prior),cls,params


def shuffle_receipts(x,groups,rng):
    # Keep receipt vectors together. Shift between bookings with the same itinerary and broad age/sleep cell.
    out=np.arange(len(x))
    for _,part in pd.DataFrame(x[:,:2]).groupby([0,1]).indices.items():
        order=part[np.argsort(groups[part],kind='stable')]
        _,multiplicity=np.unique(groups[order],return_counts=True)
        width=multiplicity.max()
        if len(order)>=2*width:
            out[order]=np.roll(order,int(rng.integers(width,len(order)-width+1)))
            assert (groups[order]!=groups[out[order]]).all()
    return out


def integrate(x,g,q,reg,model):
    prior,cl,params=model
    xx=x[q]
    _,code,size=np.unique(g[q],return_inverse=True,return_counts=True)
    qreg=np.broadcast_to(cl,(len(q),*cl.shape)).copy()
    for j in range(reg):
        qreg+=params[j][:,xx[:,j]].transpose(1,0,2)
    bills=np.zeros_like(qreg)
    for j in range(reg,x.shape[1]):
        bills+=params[j][:,xx[:,j]].transpose(1,0,2)
    own=qreg+bills
    sham=shuffle_receipts(xx,g[q],np.random.default_rng(38953))
    groups_prior=[np.broadcast_to(prior,(len(q),len(prior)))]
    for evidence in (qreg,own,qreg+bills[sham]):
        marginal=logsumexp(evidence,axis=1)
        group=group_sum(marginal,code,len(size))[code]-marginal
        groups_prior.append(prior+group)
    odds=[]
    for h in groups_prior:
        terms=logsumexp(own+h[:,None,:],axis=2)
        odds.append(terms[:,1]-terms[:,0])
    a=np.column_stack(odds)
    np.testing.assert_allclose(a[size[code]==1],np.broadcast_to(a[size[code]==1,:1],a[size[code]==1].shape),atol=1.e-9)
    return a


def calibrate(delta,context,base,y,c):
    x=context*delta[:,None]
    def loss(b):
        pred=base[:c]+x[:c]@b
        return (np.logaddexp(0,pred)-y*pred).sum()+6*b@b,x[:c].T@(expit(pred)-y)+12*b
    m=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    if not m.success:raise RuntimeError(m.message)
    return base[c:]+x[c:]@m.x


def fit(x,reg,context,manifest,g,y,t,q):
    scores=[]
    for a,b in GroupKFold(2,shuffle=True,random_state=38959).split(t,groups=g[t]):
        grow,cal=t[a],t[b]
        assert not np.isin(g[grow],g[np.r_[cal,q]]).any() and not np.isin(g[cal],g[q]).any()
        mod=learn(x,y,g,grow)
        # Each shuffling control uses donors from its own partition only.
        raw=np.vstack([integrate(x,g,ix,reg,mod) for ix in (cal,q)])
        ix=np.r_[cal,q]
        baseline=tree().fit(manifest[grow],y[grow]).predict(manifest[ix],raw_score=True)
        results=[baseline[len(cal):]]
        for j,k in [(2,1),(3,1),(2,0)]:
            results.append(calibrate(raw[:,j]-raw[:,k],context[ix],baseline,y[cal],len(cal)))
        scores.append(np.column_stack([*results,raw[len(cal):]]))
    return np.stack(scores,axis=1)


def run():
    f,y,_,ids,folds,conf,base,masks,solo,same=data()
    n=len(y)
    g=f.PassengerId.str[:4].to_numpy()
    x,reg,family=fields(f)
    views=matrices(f)
    manifest=np.column_stack(views)
    mixed=family==3
    zero=(family==0)&f[FEES].notna().all(axis=1).to_numpy()
    context=np.c_[np.ones(len(f)),mixed,zero,f.CryoSleep.eq(True),f.Age.lt(13)]
    silent,recovered=inventory(f,y,ids,folds,conf,base)
    remaining=silent&~recovered
    index=pd.Index(ids)
    results={};selections={}
    OUT.mkdir(exist_ok=True)
    for tag,fold in folds.items():
        scores=np.full((len(f),2,8),np.nan)
        for k in range(8):
            t=np.flatnonzero(fold!=k)
            with np.load(SEARCH/f'{tag}_{k}.npz') as z:
                q=index.get_indexer(z['ids'])
                assert (q>=0).all()
                np.testing.assert_array_equal(q[q<n],np.flatnonzero(fold==k))
            assert not np.isin(g[t],g[q]).any()
            assert np.isin(g,g[q]).sum()==len(q)
            path=OUT/f'{tag}_{k}.npz'
            if not path.exists():
                a=fit(x,reg,context,manifest,g,y,t,q)
                np.savez_compressed(path,ids=ids[q],t=t,labels=y[t],scores=a)
            with np.load(path) as z:
                for key,v in [('ids',ids[q]),('t',t),('labels',y[t])]:np.testing.assert_array_equal(z[key],v)
                scores[q]=z['scores']
        assert np.isfinite(scores).all()
        signed=scores*np.where(base[tag],-1.,1.)[:,None,None]
        baseline,real,sham,all_peer,own,other_traits,peer_bills,fake=signed.mean(1).T
        rules=dict(calibrated=real>0,increment_only=(real>0)&(baseline<=0)&(sham<=0),
                   over_controls=(real>0)&(real-np.maximum(baseline,sham)>conf),
                   direct_peer=peer_bills>0,posterior_crossing=(peer_bills>0)&(other_traits<=0)&(fake<=0),
                   two_models=(real>0)&(peer_bills>0)&(real>sham)&(peer_bills>fake))
        active=(~solo)&same[tag]
        selections[tag]={name:flag&active for name,flag in rules.items()}
    selections['repeat']={key:flag&selections['ordered'][key]&(base['random']==base['ordered'])
                          for key,flag in selections['random'].items()}
    for tag,flags in selections.items():
        ref='random' if tag=='repeat' else tag
        b=base[ref]
        known=masks[ref]['all']
        zones=dict(all=known,new_orders=masks[ref]['new_orders'],remaining=remaining,
                   zero_false_alarm=remaining&zero[:n]&b[:n],mixed_miss=remaining&mixed[:n]&~b[:n])
        rows={}
        for name,flag in flags.items():
            rows[name]={k:count(flag[:n],v,y!=b[:n]) for k,v in zones.items()}
            rows[name]['test']=int(flag[n:].sum())
        results[tag]=rows
        print(tag,[(k,v['all'],v['remaining'],v['test']) for k,v in rows.items()],flush=True)
    results['method']=('Learn six empirical booking types by EM on observed outcomes and manifest categories. For each '
                       'held person integrate unknown companion outcomes exactly and update the type using the actual other '
                       'members. Compare real receipts, non-bill fields alone and shuffled whole receipts. Registration and '
                       'billing marginals are conditionally independent given type and outcome; the model is approximate. '
                       'Calibrate incremental evidence on orders separate from model growth. Two full outer allocations, '
                       'including test, are aligned to joint_split_search. Only linked multi-person bookings are eligible.')
    REPORT.write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
