"""Test whether a rising transport probability with the largest personal bill identifies exceptional outcomes."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from audit_shared_failure_directions_n29 import test_consensus
from distinguish_persistent_spending_exceptions_n29 import assignments, summarize
from paired_view_interactions_n28 import matrices
from remaining_shared_misses_after_panels_n29 import repeated_objections
from three_tied_releases_n30 import data

OUT=ART/'nov30_personal_charge_reversals'


def features(frame):
    values=frame[FEES].to_numpy()
    bill=np.nan_to_num(values)
    winner=bill.argmax(1)
    maximum=bill.max(1)
    positive=maximum>0
    personal=positive&np.isin(winner,[0,3,4])
    rest=bill.copy()
    rest[np.arange(len(winner)),winner]=0
    # Keep the winner's identity fixed as its amount varies above the next-largest charge.
    amount=np.log1p(maximum-rest.max(1))
    reg,_,berth,party=matrices(frame)
    details=np.c_[np.eye(5)[winner],np.log1p(rest),np.isnan(values)]
    group=frame.PassengerId.str[:4]
    grouped=group.map(group.value_counts())
    context=np.c_[reg,berth,party,details]
    cells=pd.factorize(pd.MultiIndex.from_arrays([winner,frame.HomePlanet.fillna('?'),grouped.eq(1)]))[0]
    return context,winner,amount,cells,personal,np.log1p(maximum)


def grids(t,q,cells,winner,dose):
    grid=np.zeros((len(q),21))
    probabilities=np.linspace(.025,.975,21)
    for cell in np.unique(cells[q]):
        take=cells[q]==cell
        ref=t[cells[t]==cell]
        if len(ref)<35:
            ref=t[winner[t]==winner[q[take][0]]]
        grid[take]=np.quantile(dose[ref],probabilities)
    return grid


def predict(x,winner,dose,cells,y,t,q):
    grid=grids(t,q,cells,winner,dose)
    raw_x=np.c_[x,dose]
    result=[]
    for leaves in [9,21]:
        model=tree().set_params(num_leaves=leaves,n_estimators=170).fit(raw_x[t],y[t])
        direct=model.predict(raw_x[q],raw_score=True)
        scores=model.predict(np.c_[np.repeat(x[q],grid.shape[1],axis=0),grid.ravel()],raw_score=True).reshape(grid.shape)
        projected=np.empty(len(q));local=np.empty(len(q))
        for i,(v,z) in enumerate(zip(grid,scores)):
            monotone=isotonic_regression(z,increasing=False).x
            # Evaluate both grid curves on the same support; extrapolate the
            # difference, rather than replacing a tail observation by a grid endpoint.
            projected[i]=direct[i]+np.interp(dose[q[i]],v,monotone-z)
            local[i]=np.max(z-np.minimum.accumulate(z))
        constrained=tree().set_params(num_leaves=leaves,n_estimators=170,
            monotone_constraints=[0]*x.shape[1]+[-1]).fit(raw_x[t],y[t]).predict(raw_x[q],raw_score=True)
        result.append(np.c_[direct,projected,constrained,local])
    return np.stack(result,axis=1)


def rules(raw,b,conf):
    sign=np.where(b,-1.,1.)[:,None]
    direct,proj,constrained=[raw[:,:,j]*sign for j in range(3)]
    stable=(direct>0).all(1)
    mono=(proj>0).all(1)&(constrained>0).all(1)
    return dict(unconstrained=stable,monotone=mono,reversal_changes_sign=stable&(proj<=0).all(1),
                reversal_above_margin=stable&(direct-proj>conf[:,None]).all(1),
                two_controls=stable&(proj<=0).all(1)&(constrained<=0).all(1),
                monotone_corrects=mono&(direct<=0).all(1))


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same=data();n=len(y)
    x,winner,dose,cells,personal,logmax=features(f)
    groups=f.PassengerId.str[:4].to_numpy()
    core,prior=repeated_objections(f,y,ids,folds,conf,base,masks,solo,same)
    quiet=core&~prior.any(1)
    ref=base['random'][:n]
    cases,controls,quality=assignments(f,g,ref,y,quiet&personal[:n]&~ref,winner,logmax,conf)
    eligible_test=test_consensus(f,y,ids)
    OUT.mkdir(exist_ok=True)
    report=dict(method='Fix the largest service identity and other four charges. Compare the estimated log-odds curve along the remaining amount above the runner-up with its least-squares decreasing projection. An independently trained monotone-constrained model is the second control. Context includes cabin and other booking members. Local charge grids use training amounts only. Associations are observational.',matched=dict(pairs=len(cases),quality=quality),splits={})
    for tag,fold in folds.items():
        raw=np.zeros((len(ids),2,4))
        for k in range(9):
            t=np.flatnonzero((fold!=k)&personal[:n])
            q=np.flatnonzero((fold==k)&personal[:n]) if k<8 else n+np.flatnonzero(personal[n:])
            assert not np.isin(groups[t],groups[q]).any()
            path=OUT/(f'{tag}_{k}.npz' if k<8 else 'test.npz')
            if not path.exists():
                np.savez_compressed(path,t=t,ids=ids[q],labels=y[t],raw=predict(x,winner,dose,cells,y,t,q))
            with np.load(path) as z:
                for key,val in [('t',t),('ids',ids[q]),('labels',y[t])]:np.testing.assert_array_equal(z[key],val)
                raw[q]=z['raw']
        b=base[tag]
        rows={}
        for name,act in rules(raw,b,conf).items():
            flag=act&personal&same[tag]
            row={s:count(flag[:n],m,b[:n]!=y) for s,m in dict(masks[tag],unreached=quiet).items()}
            row['test']=int(flag[n:].sum())
            row['hard_test']=int((flag[n:]&eligible_test).sum())
            rows[name]=row
        sc=raw[:n].mean(1)
        diagnostic={name:summarize(v,cases,controls) for name,v in dict(direct=sc[:,0],projected=sc[:,1],constrained=sc[:,2],increment=sc[:,0]-sc[:,1]).items()}
        report['splits'][tag]=dict(rules=rows,matched=diagnostic)
        print(tag,[(k,v['all'],v['unreached'],v['test']) for k,v in rows.items()],diagnostic['increment'],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/personal_charge_reversals_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
