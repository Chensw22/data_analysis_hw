"""Use observed purchases among awake passengers to model latent spending propensity among sleepers."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count
from broad_repair_frontier_n30 import OUT as FRONTIER
from four_tied_releases_n30 import data
from matched_age_response_surface_n30 import hats
from route_consensus_age_receipt_n30 import membership

OUT=ART/'nov30_infer_awake_spending_for_sleepers'
REPORT=ROOT/'reports/nov23_matched_learning_curve/infer_awake_spending_for_sleepers_n30.json'
NAMES=['direct','constant_gate','age_gate','personal_gate','personal_linear']


def features(f):
    origin=pd.get_dummies(f.HomePlanet.astype('string').fillna('?'),dtype=float).to_numpy()
    other=pd.get_dummies(f[['Destination','VIP']].astype('string').fillna('?'),dtype=float).to_numpy()
    stages=np.c_[hats(f.Age.to_numpy(),[0,6,12,13,18,26,40,65,79]),f.Age.isna()]
    demo=np.c_[stages,origin,other,(stages[:,:,None]*origin[:,None,:]).reshape(len(f),-1)]
    observed=f[FEES].to_numpy()
    log=np.log1p(np.nan_to_num(observed))/6
    paid=(observed>0).any(1)
    complete=np.isfinite(observed).all(1)
    sleep=f.CryoSleep.eq(True).to_numpy(bool)
    awake=f.CryoSleep.eq(False).to_numpy(bool)
    known=sleep|awake
    main=np.c_[np.ones(len(f)),demo,sleep,sleep[:,None]*origin,sleep[:,None]*stages,
               log,(observed>0),np.isnan(observed),log.sum(1)]
    modifier=np.c_[np.ones(len(f)),stages,origin,other,sleep,sleep[:,None]*origin]
    return main,modifier,stages,demo,paid,complete,sleep,awake,known


def predict(x,modifier,rates,y,train,q,linear=False):
    g=rates[train]
    xt=x[train];mt=modifier[train];label=y[train]
    if linear:
        model=LogisticRegression(C=.3,fit_intercept=False,max_iter=500)
        model.fit(np.c_[xt,mt*g[:,None]],label)
        return model.predict_proba(np.c_[x[q],modifier[q]*rates[q,None]])[:,1]
    def target(par):
        a=xt@par[:xt.shape[1]]
        p0=expit(a);p1=expit(a+mt@par[xt.shape[1]:])
        prob=((1-g)*p0+g*p1).clip(1.e-9,1-1.e-9)
        slope=(prob-label)/(prob*(1-prob))
        d0=slope*(1-g)*p0*(1-p0)
        d1=slope*g*p1*(1-p1)
        loss=-np.where(label,np.log(prob),np.log1p(-prob)).sum()+1.667*par@par
        return loss,np.r_[xt.T@(d0+d1),mt.T@d1]+3.334*par
    opt=minimize(target,np.zeros(xt.shape[1]+mt.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':550})
    if not opt.success:raise RuntimeError(opt.message)
    a=x[q]@opt.x[:xt.shape[1]]
    return (1-rates[q])*expit(a)+rates[q]*expit(a+modifier[q]@opt.x[xt.shape[1]:])


def train_models(fx,y,group,t,q):
    assert not np.isin(group[t],group[q]).any()
    x,modifier,stages,demo,paid,complete,sleep,awake,known=fx
    scores=[]; diagnostics=[]
    for aa,bb in GroupKFold(2,shuffle=True,random_state=63217).split(t,groups=group[t]):
        gate_training=t[aa];risk_training=t[bb]
        gate_training=gate_training[awake[gate_training]&(complete[gate_training]|paid[gate_training])]
        risk_training=risk_training[known[risk_training]&(sleep[risk_training]|complete[risk_training]|paid[risk_training])]
        assert not np.isin(group[gate_training],group[risk_training]).any()
        gate=[np.full(len(x),paid[gate_training].mean())]
        for variables in (stages,demo):
            model=LogisticRegression(C=.6,max_iter=600)
            model.fit(variables[gate_training],paid[gate_training])
            gate.append(model.predict_proba(variables)[:,1])
        # Awake passenger spending is observed. A sleeper's counterfactual purchasing
        # state is unobserved and marginalized, never used as a training label.
        rates=[np.where(sleep,v,paid.astype(float)) for v in gate]
        observed=LogisticRegression(C=.3,fit_intercept=False,max_iter=500)
        xr=np.c_[x,modifier*paid[:,None]]
        observed.fit(xr[risk_training],y[risk_training])
        direct=observed.predict_proba(xr[q])[:,1]
        probs=[predict(x,modifier,r,y,risk_training,q) for r in rates]
        linear=predict(x,modifier,rates[-1],y,risk_training,q,True)
        scores.append(np.column_stack([direct,*probs,linear]))
        diagnostics.append(np.column_stack([a[q] for a in gate]))
    return np.mean(scores,axis=0),np.mean(diagnostics,axis=0)


def rules(prob,b,conf):
    direct,fixed,by_age,full,linear=(logit(prob.clip(.001,.999))*np.where(b,-1.,1.)[:,None]).T
    dual=(full>0)&(linear>0)
    return dict(personal=full>0,both=dual,above_recorded=dual&(direct<=0),
                above_age_only=dual&(by_age<=0)&(fixed<=0),
                incremental=dual&(np.minimum(full,linear)-np.maximum(fixed,by_age)>conf),
                both_over_recorded=dual&(np.minimum(full,linear)-direct>conf))


def run():
    f,y,g,ids,folds,conf,base,masks,_,same=data()
    n=len(y);b=base['random'];agreed=same['random']&same['ordered']&(b==base['ordered'])
    groups=f.PassengerId.str[:4].to_numpy()
    fx=features(f);_,_,_,_,paid,complete,sleep,awake,_=fx
    age=f.Age.to_numpy()
    origin=f.HomePlanet.eq('Earth').to_numpy()
    with np.load(FRONTIER/'aligned.npz') as z:
        for k,v in [('ids',ids),('y',y),('b',b)]:np.testing.assert_array_equal(z[k],v)
        untouched=z['scope']&~z['any']
    earth=~paid&b&origin&untouched
    assert (earth[:n]&(y!=b[:n])).sum()==220 and (earth[:n]&sleep[:n]&(y!=b[:n])).sum()==197
    positive=f[FEES].gt(0).to_numpy()
    mixed=positive[:,[1,2]].any(1)&positive[:,[0,3,4]].any(1)&~b
    targets=(~paid&b)|mixed
    partitions=dict(folds)
    for seed in [30617,63299]:
        key=np.empty(n,int)
        for k,(_,h) in enumerate(GroupKFold(8,shuffle=True,random_state=seed).split(g,groups=g)):key[h]=k
        partitions[str(seed)]=key
    OUT.mkdir(exist_ok=True)
    report={};ballots={};packet=dict(ids=ids,y=y,eligible=agreed,untouched=untouched,names=np.array(NAMES))
    def tally(flag):
        regs=dict(all=masks['random']['all'],fresh=masks['random']['new_orders'],zero_all=masks['random']['all']&~paid[:n]&b[:n],
                  mixed_all=masks['random']['all']&mixed[:n],silent=untouched[:n],zero=untouched[:n]&~paid[:n]&b[:n],
                  earth_zero=earth[:n],earth_sleep=earth[:n]&sleep[:n],mixed=untouched[:n]&mixed[:n])
        return {k:count(flag[:n],r,b[:n]!=y) for k,r in regs.items()}|dict(test=int(flag[n:].sum()),
            earth_sleep_test=int((flag[n:]&earth[n:]&sleep[n:]).sum()))
    for tag,fold in partitions.items():
        tfold=membership(groups[n:],tag,g,fold)
        probs=np.full((len(ids),len(NAMES)),np.nan)
        propensity=np.full((len(ids),3),np.nan)
        for k in range(8):
            t=np.flatnonzero(fold!=k);q=np.r_[np.flatnonzero(fold==k),n+np.flatnonzero(tfold==k)]
            path=OUT/f'{tag}_{k}.npz'
            if not path.exists():
                a,v=train_models(fx,y,groups,t,q)
                np.savez_compressed(path,ids=ids[q],t=t,labels=y[t],probs=a,propensity=v)
            with np.load(path) as z:
                for ky,v in [('ids',ids[q]),('t',t),('labels',y[t])]:np.testing.assert_array_equal(z[ky],v)
                probs[q]=z['probs'];propensity[q]=z['propensity']
        assert np.isfinite(probs).all() and np.isfinite(propensity).all()
        active=agreed&targets&(sleep|awake)
        ballots[tag]={k:v&active for k,v in rules(probs,b,conf).items()}
        valid=awake[:n]&(complete[:n]|paid[:n])
        def ll(expect,p):return np.where(expect[:,None],-np.log(p),-np.log1p(-p)).mean(0).tolist()
        report[tag]=dict(rules={k:tally(v) for k,v in ballots[tag].items()},
                         loss_purchasing_constant_age_profile=ll(paid[:n][valid],propensity[:n][valid]),
                         loss_transport=ll(y[fx[-1][:n]],probs[:n][fx[-1][:n]]))
        packet[tag]=probs;packet[tag+'_gate']=propensity
        print(tag,[(k,v['all'],v['earth_sleep'],v['earth_sleep_test']) for k,v in report[tag]['rules'].items()],flush=True)
    initial={k:np.sum([ballots[t][k] for t in [*folds,'30617']],axis=0)>=2 for k in ballots['random']}
    replicated={k:v&ballots['63299'][k] for k,v in initial.items()}
    report['two_of_three']={k:tally(v) for k,v in initial.items()}
    report['confirmed_fourth']={k:tally(v) for k,v in replicated.items()}
    clean=awake[:n]&(complete[:n]|paid[:n])
    report['observed_purchase_by_age']={k:dict(awake=int((clean&age_band).sum()),paid=int((clean&age_band&paid[:n]).sum()))
        for k,age_band in [('under13',age[:n]<13),('age13plus',age[:n]>=13)]}
    report['method']=('Fit P(any visible purchase | awake, observed age and registration), with age-only and constant controls, '
        'on bookings disjoint from the outcome training set. Under recorded sleep, purchasing propensity is latent. '
        'Marginalize the binary latent state through a shared outcome model trained on awake and sleeping passengers. '
        'For awake controls use actual purchasing; fit direct observed, age-only mixture, constant mixture and linear '
        'expected-state alternatives. Swap roles between the two order banks. Four complete grouped protocols, '
        'including an additional independently shuffled booking assignment. The latent purchasing type is a statistical '
        'model and cannot be observed among actual sleepers. No cabin, party, name, or test outcome enters.')
    np.savez_compressed(OUT/'aligned.npz',**packet)
    with np.load(OUT/'aligned.npz') as z:
        for k,v in packet.items():np.testing.assert_array_equal(z[k],v)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print('confirmed',[(k,v['all'],v['earth_sleep'],v['earth_sleep_test']) for k,v in report['confirmed_fourth'].items()],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
