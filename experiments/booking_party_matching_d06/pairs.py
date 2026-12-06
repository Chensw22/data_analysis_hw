"""Learn membership compatibility on fragments of known parties and match distinct bookings."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss


@dataclass
class Record:
    booking: int
    home: str
    side: str
    names: tuple
    size: int
    age: np.ndarray
    summary: np.ndarray


def mode(values):
    counts=Counter(values)
    return min(counts,key=lambda k:(-counts[k],k)) if counts else '?'


def manifest(root):
    fees=['RoomService','FoodCourt','ShoppingMall','Spa','VRDeck']
    cols=['PassengerId','Name','HomePlanet','Destination','Cabin','Age','CryoSleep',*fees]
    raw=pd.concat([pd.read_csv(root/'data/official'/f'{part}.csv',usecols=cols) for part in ('train','test')],ignore_index=True)
    idx=raw.PassengerId.str[:4].astype(int).to_numpy()
    def array(s):
        return s.fillna('?').astype(str).to_numpy()
    name=raw.Name.str.split()
    fields=[array(name.str[0]),array(name.str[-1]),array(raw.Cabin.str[0]),array(raw.Destination)]
    home,side=array(raw.HomePlanet),array(raw.Cabin.str[-1])
    age=raw.Age.to_numpy(float)
    sleep=raw.CryoSleep.map({True:1.,False:0.}).to_numpy(float)
    bills=raw[fees].to_numpy(float)
    paid=np.where(np.any(bills>0,axis=1),1.,np.where(np.isfinite(bills).all(1),0.,np.nan))
    def describe(rows, b, h, s):
        ages=age[rows]
        known=ages[np.isfinite(ages)]
        stage=np.array([known.mean()/50,(known<16).mean(),(known>=50).mean()]) if len(known) else np.full(3,np.nan)
        obs=np.column_stack([sleep[rows],paid[rows],np.log1p(bills[rows])])
        n=np.isfinite(obs).sum(0)
        summary=np.r_[len(rows),stage[:2],np.nansum(obs,axis=0)/np.where(n,n,np.nan)]
        return Record(b,h,s,tuple(frozenset(v[rows]) - {'?'} for v in fields),len(rows),stage,summary)
    all_rows=pd.Series(idx).groupby(idx,sort=True).indices
    rng=np.random.default_rng(74921)
    full={}
    left={}
    right={}
    for b,rows in all_rows.items():
        h=mode(set(home[rows]) - {'?'})
        s=mode(set(side[rows]) - {'?'})
        assert len(set(side[rows])-{'?'})<=1 and len(set(home[rows])-{'?'})<=1
        full[b]=describe(rows,b,h,s)
        if len(rows)>1 and '?' not in (h,s):
            shuffled=rng.permutation(rows)
            first,second=np.array_split(shuffled,2)
            left[b]=describe(first,b,h,s)
            right[b]=describe(second,b,h,s)
    return full,left,right,idx,raw.PassengerId.to_numpy(str)


def design(a,b):
    # Identity labels themselves never enter the classifier.
    traits=[]
    for u,v in zip(a.names,b.names):
        both=bool(u and v)
        traits.extend([float(both),len(u&v)/max(1,len(u|v))])
    age=np.isfinite(a.age)&np.isfinite(b.age)
    return [*traits,float(min(a.size,b.size)),float(max(a.size,b.size)),float(age[0]),
            *np.where(age,abs(a.age-b.age),0.),np.nan_to_num(a.age[1]*b.age[1])]


def derange(keys,left,right,seed):
    group=defaultdict(list)
    for k in keys:
        group[left[k].home,left[k].side].append(k)
    rng=np.random.default_rng(seed)
    examples=[]
    anchors=[]
    for members in group.values():
        if len(members)<2:continue
        order=rng.permutation(members)
        fake=np.roll(order,1)
        for a,b in zip(order,fake,strict=True):
            assert a!=b
            examples.extend([design(left[a],right[a]),design(left[a],right[b])])
            anchors.extend([a,a])
    return np.asarray(examples),np.asarray(anchors)


def candidate_cells(full):
    groups=defaultdict(list)
    for b,g in full.items():
        if '?' not in (g.home,g.side):
            groups[g.home,g.side,(b-1)//64].append(b)
    cells=[]
    for members in groups.values():
        members=sorted(members)
        n=len(members)//2
        if n:
            cells.append((np.asarray(members[:n*2:2]),np.asarray(members[1:n*2:2])))
    return cells


def learn(full,left,right):
    rng=np.random.default_rng(74922)
    keys=np.array(sorted(full))
    fold={k:i%4 for i,k in enumerate(rng.permutation(keys))}
    cells=candidate_cells(full)
    edge=np.concatenate([np.column_stack((np.repeat(a,len(b)),np.tile(b,len(a)))) for a,b in cells])
    edesign=np.array([design(full[a],full[b]) for a,b in edge])
    pairfold=np.sort([[fold[a],fold[b]] for a,b in edge],axis=1)
    predictions=np.full((len(edge),2),np.nan)
    held={a:[] for a in ('y','real','sham','no_surname')}
    for i in range(4):
        for j in range(i,4):
            bank=[b for b in left if fold[b] not in (i,j)]
            train,anchor=derange(bank,left,right,75209+i*4+j)
            target=np.tile([1,0],len(train)//2)
            flips=rng.integers(2,size=len(train)//2)
            fake=np.tile([1,0],len(flips))^np.repeat(flips,2)
            fit=lambda z,y:LogisticRegression(C=1.,max_iter=400).fit(z,y)
            real,sham=fit(train,target),fit(train,fake)
            use=np.all(pairfold==[i,j],axis=1)
            predictions[use]=np.column_stack([model.decision_function(edesign[use]) for model in (real,sham)])
            if i==j:
                test,held_anchor=derange([b for b in left if fold[b]==i],left,right,75522+i)
                assert set(anchor).isdisjoint(held_anchor)
                held['y'].extend(np.tile([1,0],len(test)//2))
                for model,name in ((real,'real'),(sham,'sham')):
                    held[name].extend(model.predict_proba(test)[:,1])
                # Diagnostics show how much genuine-party recognition depends on surname agreement.
                stripped=np.delete(train,[2,3],axis=1)
                held['no_surname'].extend(fit(stripped,target).predict_proba(np.delete(test,[2,3],axis=1))[:,1])
    assert np.isfinite(predictions).all()
    partner={m:{} for m in ('distance','real','sham')}
    gaps=defaultdict(list)
    start=0
    for a,b in cells:
        n=len(a)
        sl=slice(start,start+n*n)
        D=np.log1p(abs(a[:,None]-b))
        for name,cost in [('distance',D),('real',.10*D-predictions[sl,0].reshape(n,n)),('sham',.10*D-predictions[sl,1].reshape(n,n))]:
            ai,bi=linear_sum_assignment(cost)
            for u,v in zip(a[ai],b[bi],strict=True):
                assert u not in partner[name] and v not in partner[name]
                partner[name].update({u:v,v:u})
                gaps[name].append(abs(u-v))
        start=sl.stop
    assert start==len(edge)
    assert partner['distance'].keys()==partner['real'].keys()==partner['sham'].keys()
    metrics={name:dict(auc=float(roc_auc_score(held['y'],held[name])),log_loss=float(log_loss(held['y'],held[name]))) for name in ('real','sham','no_surname')}
    summary=dict(bookings=len(full),complete_multis_for_proxy=len(left),held_auxiliary_pairs=len(held['y']),
                 cells=len(cells),candidate_edges=len(edge),matched_distinct_orders=len(partner['real']),
                 auxiliary=metrics,median_booking_distance={name:float(np.median(v)) for name,v in gaps.items()},
                 real_changed_partners_vs_nearest=sum(partner['distance'][b]!=v for b,v in partner['real'].items()),
                 real_changed_partners_vs_sham=sum(partner['sham'][b]!=v for b,v in partner['real'].items()))
    return partner,summary
