"""Test a traveler's declared destination as a corroborator of two frozen foundation votes."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, tree
from audit_shared_failure_directions_n29 import test_consensus
from remaining_shared_misses_after_panels_n29 import repeated_objections
from tied_cabin_age_releases_n29 import data

NAME = 'corroborated_foundation_review_n30'
REPORT = ROOT/'reports/nov23_matched_learning_curve'/f'{NAME}.json'
PRIMARY = 'two_families_and_destination'


def foundations(ids, y, fold):
    with np.load(ART/'nov26_latent_passenger_difficulty/panel.npz') as z:
        for key, value in [('passenger',ids),('y',y),('fold',fold)]:
            np.testing.assert_array_equal(z[key],value)
        assert z['names'][-2]=='TabICL fare'
        tab = z['scores'][:,-2]
    with np.load(ART/'nov26_nori_nominal_geometry/aligned.npz') as z:
        for key, value in [('passenger',ids),('y',y),('fold',fold)]:
            np.testing.assert_array_equal(z[key],value)
        nori = .5*(z['indicator']+z['rotated'])
    logits=logit(np.column_stack([tab,nori]).clip(.005,.995))
    assert np.isfinite(logits).all()
    return logits


def layout(f):
    cabin=f.Cabin.str.split('/',expand=True)
    attrs=pd.DataFrame(dict(origin=f.HomePlanet,sleep=f.CryoSleep,deck=cabin[0],side=cabin[2],vip=f.VIP)).astype('string').fillna('?')
    group=f.PassengerId.str[:4]
    x=np.c_[pd.get_dummies(attrs,dtype=float),f.Age,pd.to_numeric(cabin[1]),group.map(group.value_counts())]
    # Targets are separate; neither route nor transport is part of the feature matrix.
    d=pd.Categorical(f.Destination).codes.astype(int)
    strata=pd.factorize(attrs.origin+'/'+attrs.sleep+'/'+attrs.deck)[0]
    return x,d,strata


def route_lr(x,d,strata,y,t,q):
    # The same class-conditional model shares nuisance relationships via an outcome indicator.
    known=t[d[t]>=0]
    model=tree().set_params(n_estimators=95,num_leaves=9,min_child_samples=52,n_jobs=1)
    model.fit(np.c_[x[known],y[known]],d[known])
    assert np.array_equal(model.classes_,np.arange(d.max()+1))
    likelihood=[]
    for outcome in (0,1):
        p=model.predict_proba(np.c_[x[q],np.full(len(q),outcome)])
        likelihood.append(np.log(p.clip(.015,.99)))
    delta=likelihood[1]-likelihood[0]
    obs=d[q]
    rng=np.random.default_rng(30317)
    sham=obs.copy()
    for k in np.unique(strata[q]):
        ix=np.flatnonzero((strata[q]==k)&(obs>=0))
        sham[ix]=rng.permutation(obs[ix])
    rows=np.arange(len(q))
    return np.column_stack([np.where(obs>=0,delta[rows,c.clip(min=0)],0) for c in (obs,sham)])


def rules(b,confidence,z,likelihood):
    orient=np.where(b,-1.,1.)
    votes=z*orient[:,None]
    corroboration,sham=(likelihood*orient[:,None]).T
    both=(votes>0).all(1)
    strength=votes.mean(1)
    return {'two_foundations':both,
            'two_foundations_stronger_than_parent':both&(strength>confidence),
            PRIMARY:both&(corroboration>0)&(strength+corroboration>confidence),
            'permuted_destination':both&(sham>0)&(strength+sham>confidence),
            'increment_over_two_foundations':both&(corroboration>0)&(strength<=confidence)&(strength+corroboration>confidence),
            'destination_exceeds_strongest_objection':corroboration>np.maximum(confidence,-votes.min(1)),
            'destination_plus_mean_soft_strength':(corroboration>0)&(corroboration+strength>confidence),
            'route_only':corroboration>confidence}


def metrics(flag,m,wrong):
    return [int((flag&m&wrong).sum()),int((flag&m&~wrong).sum())]


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same=data()
    n=len(y)
    groups=f.PassengerId.str[:4].to_numpy()
    z=foundations(ids,y,folds['random'])
    core,rep=repeated_objections(f,y,ids,folds,conf,base,masks,solo,same)
    quiet=core&~rep.any(1)
    assert int((quiet&(base['random'][:n]!=y)).sum())==637
    x,d,strata=layout(f)
    repl=np.full(n,-1)
    for k,(_,h) in enumerate(GroupKFold(8,shuffle=True,random_state=30351).split(g,groups=groups[:n])):
        repl[h]=k
    assert repl.min()==0
    common_test=test_consensus(f,y,ids)
    out={}
    exports={}
    for mode,fold in {**folds,'replication':repl}.items():
        ref='random' if mode=='replication' else mode
        lr=np.empty((len(f),2))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(f))
            assert not np.isin(groups[t],groups[q]).any()
            if k==8 and mode!='random':
                lr[q]=exports['random_route'][q]
            else:
                lr[q]=route_lr(x,d,strata,y,t,q)
        b=base[ref]^~same[ref]
        wrong=b[:n]!=y
        scope=dict(all=masks[ref]['all'],new_orders=masks[ref]['new_orders'],
                   consensus=masks[ref]['hard']&same[ref][:n],previously_unreached=quiet)
        out[mode]={}
        chosen=rules(b,conf,z,lr)
        common=np.r_[scope['consensus'],common_test]
        for name in ('route_only','destination_exceeds_strongest_objection','destination_plus_mean_soft_strength'):
            chosen['consensus_'+name]=chosen[name]&common
        for name,flag in chosen.items():
            delta=flag[:n]*np.where(wrong,1,-1)
            out[mode][name]=dict(scopes={s:metrics(flag[:n],m,wrong) for s,m in scope.items()},
                test=int(flag[n:].sum()),fold_net=[int(delta[scope['all']&(fold==k)].sum()) for k in range(8)])
        exports[mode+'_route']=lr
        exports[mode+'_changes']=chosen[PRIMARY]
        if mode!='random':
            np.testing.assert_array_equal(chosen[PRIMARY][n:],exports['random_changes'][n:])
        print(mode,out[mode][PRIMARY],flush=True)
    folder=ART/NAME
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/'aligned.npz',ids=ids,y=y,foundation=z,random_fold=folds['random'],
                        ordered_fold=folds['ordered'],replication_fold=repl,**exports)
    report=dict(parent='Official 59110280 (missing age) 0.82534; tied cabin-basket on common rows',
        primary=PRIMARY,rules='Require both TabICL fare and Nori nominal category logits to oppose the parent. For the primary also require the measured travel destination to give positive log likelihood to the opposing outcome, and the sum of its evidence and mean neural opposition to exceed archived parent margin. Sham swaps only the declared trip within same origin, sleep and deck in the evaluation block.',
        populations='All is the 8,532 verifiable incumbent rows. Consensus requires historical releases and seven earlier sources to agree. Previously unreached is a fixed descriptive set with 637 recurrent errors. New orders were outside one earlier model-selection split.',
        limitations='Two separately trained model families share data and travel attributes. Their cached scores always hold out random whole-booking folds. Only the route component is retrained with random, continuous, and fresh random booking assignments. Log odds are scoring heuristics, not an assertion of independent testimony. The historical labels and candidate selection were reused.',
        extensions='After the primary failed to reach earlier consensus passengers, explored destination evidence sufficient to overcome opposing neural logits. Consensus-only and soft-veto alternatives are post hoc diagnostics.',
        counts='[fixed,harmed]',results=out)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
