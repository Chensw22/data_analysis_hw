"""Transfer honest exception partitions between awake payers and sleepers without positive spending."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,FEES,count,data,tree
from conditional_challenger_confidence_n29 import load_scores
from paired_view_interactions_n28 import matrices

OUT=ART/'nov29_opposite_exception_partitions'
REPORT=ROOT/'reports/nov23_matched_learning_curve/opposite_exception_partitions.json'


def fields(frame):
    reg,fee,spatial,party=matrices(frame)
    cats=frame[['HomePlanet','Destination','VIP']].astype('string').fillna('?')
    age=frame.Age.fillna(28).to_numpy()
    portable=np.c_[pd.get_dummies(cats).to_numpy(float),frame.Age.isna(),age,spatial,party]
    paid=frame[FEES].gt(0).any(axis=1).to_numpy()
    awake=frame.CryoSleep.eq(False).to_numpy()
    sleep=frame.CryoSleep.eq(True).to_numpy()
    domain=np.select([awake&paid,sleep&~paid],[0,1],2)
    return np.c_[reg,fee,spatial,party],portable,domain,~paid


def offsets(leaf,score,event,bins):
    # Fit one penalized calibration intercept at each leaf with the passenger's
    # ordinary log-odds fixed. Empty leaves retain the ordinary estimate.
    beta=np.zeros(bins)
    for _ in range(6):
        p=expit(score+beta[leaf])
        gradient=np.bincount(leaf,weights=event-p,minlength=bins)-4*beta
        curvature=np.bincount(leaf,weights=p*(1-p),minlength=bins)+4
        beta+=np.clip(gradient/curvature,-1.5,1.5)
    return beta


def transport(geometry,source,calibrate,query,event,prior,labels,seed):
    # Source labels determine the split geometry. Target labels enter only
    # after the tree is fixed and can therefore reject a nontransferable split.
    forest=ExtraTreesClassifier(n_estimators=28,max_features=.75,min_samples_leaf=22,
                  max_depth=6,class_weight='balanced',random_state=seed,n_jobs=1)
    forest.fit(geometry[source],labels)
    out=np.zeros(len(query))
    for part in forest.estimators_:
        leaf=part.apply(geometry[calibrate])
        delta=offsets(leaf,prior[calibrate],event[calibrate].astype(float),part.tree_.node_count)
        out+=delta[part.apply(geometry[query])]
    return out/len(forest.estimators_)


def train(x,geometry,dom,expected,g,y,t,q):
    ordinary=tree().fit(x[t],y[t]).predict(x[q],raw_score=True)
    event=(expected[:len(y)]!=y)
    sign=np.where(expected,-1.,1.)
    orders=np.unique(g[t])
    half=np.random.default_rng(29195).permutation(orders)[::2]
    in_half=np.isin(g[t],half)
    out=np.zeros((len(q),3))
    for h,mask in enumerate([in_half,~in_half]):
        growth,cal=t[mask],t[~mask]
        assert not np.intersect1d(g[growth],g[cal]).size
        prior=np.zeros(len(y))
        prior[cal]=sign[cal]*tree().fit(x[growth],y[growth]).predict(x[cal],raw_score=True)
        for direction in range(3):
            src=growth[dom[growth]==direction]
            recipient=cal[dom[cal]==direction]
            positions=np.flatnonzero(dom[q]==direction)
            rows=q[positions]
            if not len(rows):continue
            across=[1-direction] if direction<2 else [0,1]
            own=transport(geometry,src,recipient,rows,event,prior,event[src],29177+h)
            true=np.zeros(len(rows));sham=np.zeros(len(rows))
            for source_domain in across:
                peer=growth[dom[growth]==source_domain]
                seed=29176+h+11*source_domain
                true+=transport(geometry,peer,recipient,rows,event,prior,event[peer],seed)
                shuffled=np.random.default_rng(seed).permutation(event[peer])
                sham+=transport(geometry,peer,recipient,rows,event,prior,shuffled,seed)
            out[positions]+=np.column_stack([own,true/len(across),sham/len(across)])/2
    return np.column_stack([ordinary,ordinary[:,None]+sign[q,None]*out])


def run():
    frame,y,g,ids,folds,strength,base,scopes,_=data();n=len(y)
    x,geometry,dom,expected=fields(frame)
    groups=frame.PassengerId.str[:4].to_numpy()
    stats={};storage={}
    for tag,fold in folds.items():
        ref=base[tag]
        z=np.empty((len(ids),4))
        for k in range(9):
            if k==8 and tag=='ordered':
                z[n:]=storage['random'][n:];continue
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(ids))
            assert not np.isin(groups[t],groups[q]).any()
            z[q]=train(x,geometry,dom,expected,groups,y,t,q)
        ordinary,own,foreign,placebo=z.T
        anchor=np.where(ref,1.,-1.)*strength
        opp=(foreign>=0)!=ref
        shift=opp&((anchor+foreign-ordinary>=0)!=ref)
        unique=shift&((anchor+foreign-placebo>=0)!=ref)
        corroborated=unique&((own>=0)!=ref)
        votes=load_scores('corroborate_tilt_pair_rank',tag,ids,y,'_votes').any(1)
        mix=load_scores('latent_travel_profile_trees',tag,ids,y)
        steps=load_scores('successive_charge_subsets',tag,ids,y)
        agree=(~votes)&((mix[:,1,2]>mix[:,0,2])==ref)&((steps[:,0]+steps[:,2::2].sum(1)>=0)==ref)
        hard=scopes[tag]['hard']
        comparisons={**scopes[tag],'hard_five':hard&agree[:n]}
        for name,d,prior_class in [('awake_paid_to_transported',0,False),('sleeper_no_visible_spend_to_stayed',1,True)]:
            # Scope includes ordinary correctly classified people so a proposed
            # correction of the desired polarity can also incur a counted harm.
            eligible=(dom[:n]==d)&(ref[:n]==prior_class)
            comparisons[name]=scopes[tag]['all']&eligible
            comparisons['hard_'+name]=hard&eligible
            comparisons['hard_five_'+name]=hard&agree[:n]&eligible
        wr=ref[:n]!=y
        flags=dict(ordinary=(ordinary>=0)!=ref,own=(own>=0)!=ref,foreign=opp,shuffled=(placebo>=0)!=ref,
                   foreign_increment=shift,unique_cross_domain=unique,own_confirmed=corroborated)
        acc={}
        for key,act in flags.items():
            impact={k:count(act[:n],m,wr) for k,m in comparisons.items()}
            impact['test']=int(act[n:].sum())
            impact['accuracy']=float(((ref[:n]^act[:n])==y)[scopes[tag]['all']].mean())
            acc[key]=impact
        stats[tag]=dict(results=acc,coverage={key:dict(size=int(m.sum()),errors=int((m&wr).sum())) for key,m in comparisons.items()})
        storage[tag]=z
        print(tag,acc['unique_cross_domain'],flush=True)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,fold=folds['random'],ordered_fold=folds['ordered'],**storage)
    REPORT.write_text(json.dumps(stats,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
