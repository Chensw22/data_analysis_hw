"""Fit age effects within comparable manifests and allow the age contrast to vary smoothly along cabin lanes."""
import json

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count,tree
from matched_receipt_risk_sets_n29 import design as receipt_design
from paired_view_interactions_n28 import matrices
from remaining_shared_misses_after_panels_n29 import repeated_objections
from tied_cabin_age_releases_n29 import data


def hats(value,knots):
    known=np.isfinite(value)
    v=np.interp(np.where(known,value,knots[0]),knots,np.arange(len(knots)))
    return np.maximum(1-abs(v[:,None]-np.arange(len(knots))),0)*known[:,None]


def design(f):
    _,fees,berth,party=matrices(f)
    cabin=f.Cabin.str.split('/',expand=True)
    deck=cabin[0].fillna('?')
    side=cabin[2].fillna('?')
    lane=deck+'/'+side
    position=pd.to_numeric(cabin[1]).groupby(lane).rank(pct=True).to_numpy()
    _,_,dom,_,_=receipt_design(f)
    info=f[['HomePlanet','CryoSleep','Destination','VIP']].astype('string').fillna('?')
    cat=pd.get_dummies(info,dtype=float).to_numpy()
    context=np.c_[cat,fees,berth,party]
    cell=pd.factorize(info.HomePlanet+'/'+info.CryoSleep+'/'+deck+'/'+pd.Series(dom).astype(str))[0]
    a=hats(f.Age.to_numpy(),[0,6,12,17,22,29,40,55,79])
    location=hats(position,np.linspace(0,1,6))
    label=pd.DataFrame(dict(lane=lane,dom=dom.astype(str),sleep=info.CryoSleep,origin=info.HomePlanet))
    main=pd.get_dummies(label,dtype=float).to_numpy()
    varying=np.c_[location,location*(side=='S').to_numpy()[:,None],location*(dom==0)[:,None],
                  location*(deck=='G').to_numpy()[:,None]]
    return context,a,cell,main,varying,dom


def centered(age,cell,t):
    mean=np.zeros((cell.max()+1,age.shape[1]))
    np.add.at(mean,cell[t],age[t])
    size=np.bincount(cell[t],minlength=len(mean))
    mean=(mean+16*age[t].mean(0))/(size[:,None]+16)
    return np.where(age.sum(1)[:,None]>0,age-mean[cell],0.)


def crossed(a,b):
    return (a[:,:,None]*b[:,None,:]).reshape(len(a),-1)


def offset_fit(x,y,t,q,prior):
    a=x[t];target=y[t];offset=prior[t]
    def objective(beta):
        z=offset+a@beta
        return (np.sum(np.logaddexp(0,z)-target*z)+3*(beta@beta),
                np.asarray(a.T@(expit(z)-target)).ravel()+6*beta)
    opt=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':180})
    if not opt.success:raise RuntimeError(opt.message)
    return prior[q]+x[q]@opt.x


def fit(x,age,cell,main,varying,y,g,t,q):
    rng=np.random.default_rng(30011)
    prior=np.zeros(len(g));test=[]
    for aa,hh in GroupKFold(3,shuffle=True,random_state=30237).split(t,groups=g[t]):
        a,h=t[aa],t[hh]
        assert not np.isin(g[a],g[np.r_[h,q]]).any()
        model=tree().fit(x[a],y[a])
        sc=model.predict(x[np.r_[h,q]],raw_score=True)
        prior[h]=sc[:len(h)];test.append(sc[len(h):])
    prior[q]=np.mean(test,axis=0)
    act=centered(age,cell,t)
    simple=sparse.csr_matrix(np.c_[act,crossed(act,main)])
    interaction=crossed(act,varying)
    shuffled=act.copy()
    for ids in [t,q]:
        for c in np.unique(cell[ids]):
            batch=ids[cell[ids]==c]
            shuffled[batch]=act[rng.permutation(batch)]
    return np.column_stack([prior[q],offset_fit(simple,y,t,q,prior),
        offset_fit(sparse.hstack([simple,interaction],format='csr'),y,t,q,prior),
        offset_fit(sparse.hstack([simple,crossed(shuffled,varying)],format='csr'),y,t,q,prior)])


def rules(raw,b,conf):
    prior,ordinary,spatial,shuffle=(raw*np.where(b,-1.,1.)[:,None]).T
    return dict(age=ordinary>0,location=spatial>0,new_age=(ordinary>0)&(prior<=0),
                new_spatial=(spatial>0)&(ordinary<=0),
                beyond_shuffled=(spatial>0)&(ordinary<=0)&(shuffle<=0),
                strong=(spatial>0)&(spatial-ordinary>conf)&(spatial-shuffle>conf))


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same=data();n=len(y)
    x,age,cell,main,varying,dom=design(f)
    groups=f.PassengerId.str[:4].to_numpy()
    core,rep=repeated_objections(f,y,ids,folds,conf,base,masks,solo,same)
    quiet=core&~rep.any(1)
    out=ART/'nov30_matched_age_response_surface';out.mkdir(exist_ok=True)
    results={}
    for tag,fold in folds.items():
        raw=np.zeros((len(ids),4))
        for k in range(9):
            t=np.flatnonzero(fold!=k);q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(ids))
            path=out/(f'{tag}_{k}.npz' if k<8 else 'test.npz')
            if not path.exists():
                scores=fit(x,age,cell,main,varying,y,groups,t,q)
                np.savez_compressed(path,t=t,labels=y[t],ids=ids[q],scores=scores)
            with np.load(path) as z:
                for key,val in [('t',t),('labels',y[t]),('ids',ids[q])]:
                    np.testing.assert_array_equal(z[key],val)
                raw[q]=z['scores']
        b=base[tag];rows={}
        for key,change in rules(raw,b,conf).items():
            rows[key]={}
            for code,zone in dict(all=np.ones(len(f),bool),zero=dom==0,personal=dom==2).items():
                flag=change&zone&same[tag]&f.Age.notna().to_numpy()
                row={s:count(flag[:n],m,b[:n]!=y) for s,m in dict(masks[tag],persistent=quiet).items()}
                row['test']=int(flag[n:].sum());rows[key][code]=row
        results[tag]=rows
        print(tag,[(k,v['all']['all'],v['zero']['persistent'],v['all']['test']) for k,v in rows.items()],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/matched_age_response_surface_n30.json').write_text(json.dumps(dict(
        results=results,method='Cross-fit an outcome offset without own age, add centered age basis within origin/sleep/deck/spending profile, then permit spatially varying age effects. Null shuffles only the age vector used for spatial interactions within each cell separately for development and query.'),indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
