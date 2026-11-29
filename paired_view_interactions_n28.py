"""Fit signed interactions between passenger evidence views and test them on held bookings."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits
from combine_profile_and_bill_review_n28 import BASE,NAME,decisions,flags,load_data,source
from archive_source_harm_veto_n28 import inputs
from repeated_archive_misses_n26 import ART,ROOT,cohort,count
from price_implied_deck_n26 import FEES


def six_versions(frame,y,fold,ids,seven,versions):
    n=len(y); result={}
    _,fifth,_=source(BASE,frame.iloc[n:])
    _,sixth,_=source(NAME,frame.iloc[n:])
    for tag,old in versions.items():
        raw=load_data('nov28_foundation_support_for_mechanisms',ids,y,fold,tag)
        views=load_data('nov28_pooled_foundation_challenge',ids,y,fold,tag)
        loc=load_data('nov28_exact_profile_location_rank',ids,y,fold,tag)
        base=old[:,0]
        newer=base^decisions(base,old,raw,seven)['any_tied_and_raw']
        latest=newer^flags(base,old,seven,raw,loc[:,0],loc[:,2]>0,views)
        np.testing.assert_array_equal(newer[n:],fifth)
        np.testing.assert_array_equal(latest[n:],sixth)
        result[tag]=np.column_stack([old,newer,latest])
    return result


def matrices(frame):
    cabin=frame.Cabin.str.split('/',expand=True)
    group=frame.PassengerId.str[:4]
    def dummies(cols):
        return pd.get_dummies(pd.DataFrame(cols).astype('string').fillna('?'),dtype=float).to_numpy()
    age=frame.Age.fillna(28).to_numpy()
    reg=np.c_[dummies(frame[['HomePlanet','CryoSleep','Destination','VIP']]),frame.Age.isna(),
              age/35,np.maximum(0,age[:,None]-[12,20,40])/30]
    fees=frame[FEES]
    amounts=np.log1p(fees.fillna(0))
    total=fees.sum(axis=1)
    bills=np.column_stack([amounts/5,fees.isna(),fees.gt(0),np.maximum(0,amounts-5)/2,
                           np.log1p(total)/6,fees.fillna(0).div(total.clip(lower=1),axis=0)])
    order=group.map(group.value_counts()).to_numpy()
    berth=pd.to_numeric(cabin[1]).fillna(-100).to_numpy()/1000
    spatial=np.c_[dummies({'deck':cabin[0],'side':cabin[2]}),berth,np.maximum(0,berth[:,None]-[.3,.7,1.3]),
                  frame.Cabin.isna(),np.log1p(frame.Cabin.map(frame.Cabin.value_counts()).fillna(1))]
    personal=np.column_stack([frame.CryoSleep.eq(True),frame.Age.lt(13),fees.gt(0),amounts/5])
    sibling=pd.DataFrame(personal).groupby(group).transform('sum').to_numpy()-personal
    party=np.c_[np.log1p(order),pd.to_numeric(frame.PassengerId.str[5:])/4,sibling/np.maximum(1,order-1)[:,None]]
    return [reg,bills,spatial,party]


def fit(views,y,t,q,interactive,seed):
    # An additive and a paired-view fit share all single-view terms and their widths.
    # The paired fit permits spending effects to change with registration, and
    # cabin effects to change with booking composition.
    normalized=[]
    for x in views:
        sd=x[t].std(0).clip(.15)
        normalized.append(np.c_[np.ones(len(x)),((x-x[t].mean(0))/sd).clip(-6,6)])
    train=[a[t] for a in normalized]; width=6
    shapes=[(a.shape[1],width) for a in train]
    pairs=[(0,1),(2,3)] if interactive else []
    shapes.extend([(len(views)+len(pairs),width),(1,)])
    offsets=np.cumsum([0,*[int(np.prod(s)) for s in shapes]])
    rng=np.random.default_rng(seed)
    start=rng.normal(0,.14,offsets[-1])
    def unpack(flat):
        return [flat[a:b].reshape(s) for a,b,s in zip(offsets[:-1],offsets[1:],shapes,strict=True)]
    def forward(xs,parameters):
        *weights,betas,bias=parameters
        h=[np.tanh(a@w) for a,w in zip(xs,weights,strict=True)]
        features=h+[h[i]*h[j] for i,j in pairs]
        return bias+sum(a@b for a,b in zip(features,betas,strict=True)),h,features
    def objective(flat):
        params=unpack(flat);betas=params[-2]
        pred,h,features=forward(train,params)
        r=expit(pred)-y[t]
        loss=np.sum(np.logaddexp(0,pred)-y[t]*pred)
        deriv=[np.broadcast_to(v,a.shape).copy() for v,a in zip(betas[:4],h,strict=True)]
        for k,(i,j) in enumerate(pairs):
            deriv[i]+=h[j]*betas[4+k];deriv[j]+=h[i]*betas[4+k]
        gradients=[a.T@((r[:,None]*d)*(1-state**2)) for a,d,state in zip(train,deriv,h,strict=True)]
        gradients.extend([np.stack([a.T@r for a in features]),np.array([r.sum()])])
        penalty=3.
        return loss+penalty*np.dot(flat,flat),np.concatenate([v.ravel() for v in gradients])+2*penalty*flat
    solved=minimize(objective,start,jac=True,method='L-BFGS-B',options={'maxiter':2400,'ftol':2.e-7})
    if not solved.success: raise RuntimeError(solved.message)
    return forward([a[q] for a in normalized],unpack(solved.x))[0]


def run():
    frame,y,g,f,ids,_,_,seven,versions=inputs();n=len(y);p=versions['random'][:,0]
    six=six_versions(frame,y,f,ids,seven,versions)
    x=matrices(frame)
    known,fresh=cohort(frame.iloc[:n],y,f)[2:];wrong=p[:n]!=y
    margin=np.where(p,1.,-1.)*np.abs(logit(np.median(seven[:,1:4],axis=1).clip(.003,.997)))
    groups=frame.PassengerId.str[:4].to_numpy()
    ordered=np.empty(n,int)
    for i,part in enumerate(np.array_split(np.unique(g),8)):ordered[np.isin(g,part)]=i
    costs=frame[FEES].gt(0).any(axis=1).to_numpy()
    many=frame.groupby(frame.PassengerId.str[:4]).PassengerId.transform('size').gt(1).to_numpy()
    results,arrays={},{}
    dest=ART/'nov28_paired_view_interactions';dest.mkdir(exist_ok=True)
    for tag,fold in [('random',f),('ordered',ordered)]:
        score=np.empty((len(frame),2,2))
        for i in range(9):
            t=np.flatnonzero(fold!=i)
            q=np.flatnonzero(fold==i) if i<8 else np.arange(n,len(frame))
            assert not np.isin(groups[t],groups[q]).any()
            if tag=='ordered' and i==8:
                score[q]=arrays['random'][q];continue
            cache=dest/f'{tag}_{i}.npz'
            if not cache.exists():
                predictions=np.stack([np.column_stack([fit(x,y,t,q,choice,seed) for seed in [28104,28114]])
                                      for choice in [False,True]],axis=1)
                np.savez_compressed(cache,t=t,q=q,passenger=ids[q],labels=y[t],predictions=predictions)
            with np.load(cache) as z:
                for key,value in [('t',t),('q',q),('labels',y[t]),('passenger',ids[q])]:np.testing.assert_array_equal(z[key],value)
                score[q]=z['predictions']
        direct,interaction=score.mean(2).T
        contrary=(interaction>=0)!=p
        incremental=contrary&((margin+interaction-direct>=0)!=p)
        both=((score[:,1,:]>=0)!=p[:,None])&((margin[:,None]+score[:,1,:]-score[:,0,:]>=0)!=p[:,None])
        same=(six[tag]==p[:,None]).all(1)
        assert same[n:].sum()==4172
        hard=same&((seven>=.5)==p[:,None]).all(1)
        scopes={'all':known,'new_orders':known&fresh,'six':known&same[:n],'six_seven':known&hard[:n]}
        for paid in [False,True]:
            for multi in [False,True]:
                scopes[f'shared_paid_{paid}_party_{multi}']=known&hard[:n]&(costs[:n]==paid)&(many[:n]==multi)
        row={'native_accuracy':np.mean((score[:n].mean(2)>=0)==y[:,None],axis=0).tolist(),'rules':{}}
        for kind,flag in [('direct',contrary),('incremental',incremental),('two_seeds',both.all(1))]:
            row['rules'][kind]={s:dict(passengers=int(m.sum()),baseline_errors=int((m&wrong).sum()),**count(flag[:n],m,wrong)) for s,m in scopes.items()}
            row['rules'][kind].update(test=int(flag[n:].sum()),test_six=int((flag[n:]&same[n:]).sum()))
        results[tag]=row;arrays[tag]=score
        print(tag,row['native_accuracy'],row['rules']['two_seeds']['all'],flush=True)
    np.savez_compressed(dest/'aligned.npz',ids=ids,y=y,fold=f,**arrays)
    (ROOT/'reports/nov23_matched_learning_curve/paired_view_interactions.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
