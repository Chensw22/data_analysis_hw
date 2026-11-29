"""Test observable child–adult links against uniform and shuffled links in the same bookings."""
import itertools
import json

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from adjudicate_tied_release_objections_n29 import evidence
from age_hazard_evidence_n29 import FEES, ROOT, count, tree
from paired_view_interactions_n28 import matrices
from tied_cabin_age_releases_n29 import data

REPORT=ROOT/'reports/nov23_matched_learning_curve/guardian_evidence_n29.json'


def link_probability(gaps,same_cabin):
    m,a=gaps.shape
    # This scores alternative observable accompaniment patterns. Actual parentage
    # is unknown. Simultaneous assignments allow siblings to share an adult.
    choices=np.asarray(list(itertools.product(range(a),repeat=m)))
    cost=np.maximum(12-gaps,0)/4+np.maximum(gaps-55,0)/24-1.5*same_cabin
    energy=cost[np.arange(m),choices].sum(1)
    for adult in range(a):
        load=(choices==adult).sum(1)
        energy+=.45*load*(load-1)/2
    weights=softmax(-energy)
    return np.column_stack([(weights[:,None]*(choices==adult)).sum(0) for adult in range(a)])


def observed_links(frame):
    groups=frame.PassengerId.str[:4]
    age=frame.Age.to_numpy()
    cab=frame.Cabin.fillna('?').to_numpy()
    fees=frame[FEES]
    p=np.column_stack([np.nan_to_num(age,nan=28)/40,frame.CryoSleep.eq(True),
                       frame.CryoSleep.isna(),frame.VIP.eq(True),frame.HomePlanet.eq('Europa'),
                       fees.gt(0),np.log1p(fees.fillna(0))/6,fees.isna().any(axis=1)])
    n=len(frame)
    flags=np.zeros((n,7));width=p.shape[1]
    # Last two entries represent incoming link mass and same-cabin probability.
    systems=[np.zeros((n,width+2)) for _ in range(3)]
    rng=np.random.default_rng(292511)
    for members in groups.groupby(groups).indices.values():
        kids=members[age[members]<18];adults=members[age[members]>=18]
        flags[members]=[len(members),len(kids),len(adults),np.isnan(age[members]).sum(),
                        (age[members]<=12).sum(),len(kids)>0 and len(adults)>0,len(kids)>0 and len(adults)==0]
        if not len(kids) or not len(adults):continue
        same=(cab[kids,None]==cab[adults])&(cab[kids,None]!='?')
        prob=link_probability(age[adults][None,:]-age[kids,None],same)
        uniform=np.full(prob.shape,1/len(adults))
        # Rotate adult identities within this group, preserving all its attributes
        # and per-child link weight distribution. Never rotate to another booking.
        perm=rng.permutation(len(adults))
        if len(adults)>1 and np.any(perm==np.arange(len(adults))):
            perm=np.roll(np.arange(len(adults)),rng.integers(1,len(adults)))
        for x,w in zip(systems,[uniform,prob,prob[:,perm]]):
            mass=w.sum(0)
            reverse=w.T/mass[:,None]
            x[kids]=np.c_[w@p[adults],w.sum(1),(same*w).sum(1)]
            x[adults]=np.c_[reverse@p[kids],mass,(same.T*reverse).sum(1)]
    valid=frame.Cabin.notna()
    cross=groups[valid].groupby(frame.Cabin[valid]).nunique()
    relevant=flags[:,1]>0
    return flags,systems,relevant,dict(observed_cabins=len(cross),cabins_spanning_bookings=int(cross.gt(1).sum()),
                                    missing_cabin=int((~valid).sum()))


def run():
    frame,y,g,ids,folds,conf,base,masks,solo,agreement=data();n=len(y)
    flags,systems,eligible,manifest=observed_links(frame)
    full=np.column_stack(matrices(frame))
    status=np.c_[full,flags]
    uniform,real,sham=systems
    distinguishable=(abs(real-uniform).max(1)>1e-8)
    views=[full,status,np.c_[status,uniform],np.c_[status,real],np.c_[status,sham]]
    group=frame.PassengerId.str[:4].to_numpy()
    child=frame.Age.le(12).to_numpy()
    paid=frame[FEES].gt(0).any(axis=1).to_numpy()
    common=(base['random'][:n]==base['ordered'][:n])
    for tag in folds:
        common&=masks[tag]['hard']&agreement[tag][:n]&evidence(tag,base[tag],ids,y,conf,paid,solo)[0][:n,0]
    assert common.sum()==144
    summary={'observed_manifest':manifest,'affected_population':{
        k:{'training':int(m[:n].sum()),'test':int(m[n:].sum())} for k,m in
        [('age_le_12',child),('age_le_12_no_observed_adult',child&(flags[:,2]==0)),
         ('child_booking',eligible),('different_probabilities_than_uniform',distinguishable)]}}
    scores={}
    for tag,part in folds.items():
        z=np.empty((len(ids),5))
        for k in range(9):
            if k==8 and tag=='ordered':
                z[n:]=scores['random'][n:];continue
            t=np.flatnonzero(part!=k);q=np.flatnonzero(part==k) if k<8 else np.arange(n,len(ids))
            assert not np.isin(group[t],group[q]).any()
            for j,x in enumerate(views):
                clf=tree().set_params(n_estimators=155,num_leaves=17,min_child_samples=35)
                z[q,j]=clf.fit(x[t],y[t]).predict(x[q],raw_score=True)
        scores[tag]=z
        b=base[tag];marg=np.where(b,1.,-1.)*conf
        coord,status_score,avg,edge,control=z.T
        shifted=lambda before,after: ((after>=0)!=b)&((marg+after-before>=0)!=b)
        # Intervention requiring source information is restricted to records
        # whose respective measured child/adult attributes can actually change.
        increments=eligible&shifted(coord,status_score)
        average=(flags[:,5]>0)&shifted(status_score,avg)
        link=distinguishable&shifted(avg,edge)
        confirmed=link&shifted(control,edge)
        actions={'ordinary':(coord>=0)!=b,'native_weighted':(edge>=0)!=b,
                 'child_household_state':increments,'adult_child_mean':average,
                 'specific_link':link,'placebo_confirmed_link':confirmed,
                 'any_linked_child_adult':(flags[:,5]>0)&shifted(status_score,edge)}
        scopes={**masks[tag],'tied':masks[tag]['all']&agreement[tag][:n],
            'hard_tied':masks[tag]['hard']&agreement[tag][:n],
            'original_144':common,'children':masks[tag]['all']&child[:n],
            'children_no_known_adult':masks[tag]['all']&child[:n]&(flags[:n,2]==0),
            'known_adult_present':masks[tag]['all']&child[:n]&(flags[:n,2]>0),
            'dyads':masks[tag]['all']&(flags[:n,0]==2),
            'specific_link_available':masks[tag]['all']&distinguishable[:n]}
        wrong=b[:n]!=y
        summary[tag]={'population':{s:dict(rows=int(m.sum()),errors=int((m&wrong).sum())) for s,m in scopes.items()},
                       'policies':{}}
        for k,v in actions.items():
            row={s:count(v[:n],m,wrong) for s,m in scopes.items()}
            row['test']=int(v[n:].sum());row['test_tied']=int((v[n:]&agreement[tag][n:]).sum())
            summary[tag]['policies'][k]=row
        print(tag,[(k,p['all'],p['original_144']) for k,p in summary[tag]['policies'].items()],flush=True)
    REPORT.write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
