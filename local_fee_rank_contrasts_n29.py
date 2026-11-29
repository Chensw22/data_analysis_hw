"""Estimate transport odds from one-service matched rank contrasts to other booking outcomes."""
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import data, ART, ROOT, FEES, count
from kaggle_workflow import validate_submission, sha256
from verify_zero_receipt_density_n29 import NAME as BASE, source

OUT=ART/'nov29_local_fee_rank_contrasts'
REPORT=ROOT/'reports/nov23_matched_learning_curve/local_fee_rank_contrasts.json'
NAME='proposal_n29_local_fee_rank_contrasts'
K=54


def design(frame):
    cabin=frame.Cabin.str.split('/',expand=True)
    group=frame.PassengerId.str[:4]
    cat=pd.DataFrame(dict(planet=frame.HomePlanet,destination=frame.Destination,deck=cabin[0],side=cabin[2],
                          cryo=frame.CryoSleep,vip=frame.VIP)).astype('string').fillna('?')
    reg=np.c_[pd.get_dummies(cat).to_numpy(float),frame.Age.fillna(-14)/32,
              pd.to_numeric(cabin[1]).fillna(-300)/950,np.log(group.map(group.value_counts()))*.65]
    amount=frame[FEES].to_numpy()
    positive=amount>0
    log=np.log1p(np.nan_to_num(amount))
    coords=[]
    for j in range(5):
        use=np.arange(5)!=j
        coords.append(np.ascontiguousarray(np.c_[reg,log[:,use]/3,positive[:,use]*.55,np.isnan(amount[:,use])*.9]))
    modifiers=np.c_[frame.Age.fillna(28)/40,frame.HomePlanet.eq('Europa'),frame.HomePlanet.eq('Mars'),
                    frame.CryoSleep.eq(True),np.log(group.map(group.value_counts()))/2]
    return coords,amount,modifiers


def neighborhood_index(coords,groups):
    # Pre-index only covariates. Filter all outer-held bookings before learning
    # a rank or looking up an outcome. Exact training-tree fallback handles sparse blocks.
    _,indices=cKDTree(coords).query(coords,k=165)
    return indices


def neighbors(x,indices,train,rows,groups):
    enabled=np.zeros(len(x),bool);enabled[train]=True
    pool=indices[rows]
    allowed=enabled[pool]&(groups[pool]!=groups[rows,None])
    enough=allowed.sum(1)>=K
    order=np.argsort(~allowed[enough],axis=1,kind='stable')[:,:K]
    out=np.empty((len(rows),K),int)
    out[enough]=np.take_along_axis(pool[enough],order,axis=1)
    if not enough.all():
        chosen=rows[~enough]
        _,ix=cKDTree(x[train]).query(x[chosen],k=K+12)
        pool=train[ix];legal=groups[pool]!=groups[chosen,None]
        rank=np.argsort(~legal,axis=1,kind='stable')[:,:K]
        out[~enough]=np.take_along_axis(pool,rank,axis=1)
    assert enabled[out].all() and (groups[out]!=groups[rows,None]).all()
    return out


def terms(amount,context,rows,idx,select=None):
    values=amount[idx];current=amount[rows,None]
    # Preserve the probability mass at zero; missing is a separate indicator.
    reference=np.where(np.isnan(values),-1,values)
    q=np.where(np.isnan(current),-1,current)
    rank=(np.sum(reference<q,axis=1)+.5*np.sum(reference==q,axis=1))/K
    other=(rankdata(reference,axis=1,method='average')-.5)/K
    if select is not None:
        idx=np.take_along_axis(idx,select,axis=1)
        other=np.take_along_axis(other,select,axis=1)
        values=amount[idx]
    delta=rank[:,None]-other
    orig=np.log1p(np.nan_to_num(current))/5
    paired=np.log1p(np.nan_to_num(values))/5
    d=orig-paired
    active=(current>0).astype(float)-(values>0)
    miss=np.isnan(current).astype(float)-np.isnan(values)
    both=(current>0)&(values>0)
    features=[delta,d,active,miss,delta*both,
              np.maximum(rank[:,None]-.8,0)-np.maximum(other-.8,0)]
    for j in range(context.shape[1]):
        center=(context[rows,j,None]+context[idx,j])*.5
        features.extend([delta*center, d*center])
    return np.stack(features,axis=2)


def predict_one(x,candidates,amount,context,groups,train,query,y,seed):
    t_refs=neighbors(x,candidates,train,train,groups)
    q_refs=neighbors(x,candidates,train,query,groups)
    # Sample training pairs without looking at the labels; condition only on
    # their outcomes differing so that the higher-odds outcome is identified.
    draw=np.random.default_rng(seed).integers(K,size=(len(train),8))
    picked=np.take_along_axis(t_refs,draw,axis=1)
    diff=y[train,None]!=y[picked]
    features=terms(amount,context,train,t_refs,draw)[diff]
    label=np.broadcast_to(y[train,None],diff.shape)[diff]
    model=LogisticRegression(C=.2,fit_intercept=False,max_iter=250,solver='lbfgs')
    model.fit(features,label)
    width=len(model.coef_[0])
    score=terms(amount,context,query,q_refs).reshape(-1,width)@model.coef_[0]
    score=score.reshape(-1,K)
    # For each candidate log-odds theta, the matched references should average
    # sigmoid(theta - learned within-pair contrast) in the observed proportion.
    # Add four equivalent reference outcomes at the outer training prevalence.
    prop=(y[q_refs].sum(1)+4*y[train].mean())/(K+4)
    intercept=logit(prop)
    low=np.full(len(query),-16.);high=-low
    for _ in range(24):
        mid=(high+low)/2
        above=expit(mid[:,None]-score).mean(1)>prop
        low=np.where(above,low,mid);high=np.where(above,mid,high)
    return np.column_stack([intercept,(low+high)/2])


def policies(base,strength,z):
    prior=z[:,:,0];fitted=z[:,:,1]
    changed=(fitted.mean(1)>=0)!=base
    margin=np.where(base,1.,-1.)*strength
    shift=((margin+(fitted-prior).mean(1)>=0)!=base)&changed
    direction=((fitted>=0)!=base[:,None]).sum(1)
    return dict(matched_votes=(prior.mean(1)>=0)!=base,rank_odds=changed,increment=shift,
                three_services=shift&(direction>=3),four_services=shift&(direction>=4))


def run():
    frame,y,g,ids,folds,conf,base,masks,_=data();n=len(y)
    groups=frame.PassengerId.str[:4].to_numpy()
    coords,amount,context=design(frame)
    lookup=[neighborhood_index(x,groups) for x in coords]
    out={};report={};coverage={}
    for mode,part in folds.items():
        z=np.empty((len(ids),5,2))
        for k in range(9):
            if mode=='ordered' and k==8:
                z[n:]=out['random'][n:];continue
            t=np.flatnonzero(part!=k);q=np.flatnonzero(part==k) if k<8 else np.arange(n,len(ids))
            assert not np.isin(groups[t],groups[q]).any()
            for j,x in enumerate(coords):
                z[q,j]=predict_one(x,lookup[j],amount[:,j],context,groups,t,q,y,29177+j)
        flags=policies(base[mode],conf,z);wrong=base[mode][:n]!=y
        rows={}
        for key,flag in flags.items():
            row={h:count(flag[:n],mask,wrong) for h,mask in masks[mode].items()}
            row['test']=int(flag[n:].sum());row['accuracy']=float(((flag[:n]^base[mode][:n])==y)[masks[mode]['all']].mean())
            rows[key]=row
        report[mode]=rows;out[mode]=z
        coverage[mode]={h:dict(passengers=int(m.sum()),errors=int((m&wrong).sum())) for h,m in masks[mode].items()}
        print(mode,[(k,(r['all'],r['hard'])) for k,r in rows.items()],flush=True)
    rule='three_services'
    keep=all(all(report[m][rule][s]['fixed']>report[m][rule][s]['harmed'] for s in ['all','shared']) for m in folds)
    report['selection']=dict(rule=rule,eligible=keep,scopes=coverage)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,fold=folds['random'],ordered_fold=folds['ordered'],**out)
    if keep and report['random'][rule]['test']>0:
        dest=ART/NAME;dest.mkdir(exist_ok=True)
        soft,official,digest=source(BASE,frame.iloc[n:])
        np.testing.assert_array_equal(official,base['random'][n:]);np.testing.assert_array_equal(out['random'][n:],out['ordered'][n:])
        inp=dest/'inputs.npz'
        np.savez_compressed(inp,ids=ids[n:],soft=soft,z=out['random'][n:],conf=conf[n:])
        with np.load(inp) as a:
            flag=policies(a['soft']>=.5,a['conf'],a['z'])[rule]
            prob=np.where(flag,np.where(soft==.5,np.nextafter(.5,0),1-soft),soft)
            np.testing.assert_array_equal(prob>=.5,official^flag)
            csv=dest/'submission.csv';pd.DataFrame(dict(PassengerId=a['ids'],Transported=prob>=.5)).to_csv(csv,index=False)
            pd.DataFrame(dict(PassengerId=a['ids'],probability=prob,reload_probability=prob)).to_csv(dest/'test_probabilities.csv',index=False)
        entry=validate_submission(csv,ROOT/'data/raw/test.csv')
        entry.update(version=NAME.removeprefix('proposal_'),parents={BASE:digest},changed=int(flag.sum()),model_sha256=sha256(inp),reload_difference=0,training_rows=n)
        report['selection']['duplicate']=any(json.loads(r.read_text()).get('file_sha256')==entry['sha256'] for r in (ROOT/'reports').glob('*/online_attempts/*.json'))
        if not report['selection']['duplicate']:
            for d in [dest,ROOT/'reports'/NAME]:
                d.mkdir(exist_ok=True)
                (d/'manifest.json').write_text(json.dumps(entry,indent=2)+'\n')
                (d/'selection.json').write_text(json.dumps(dict(rule=rule,reference=BASE),indent=2)+'\n')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
