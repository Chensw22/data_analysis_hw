"""Combine a surprise-enriched demonstration panel with a multitask probability in TabICL."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import logit

from joint_service_family_tabicl_n29 import design, OUT as JOINT
from full_roster_booking_validation_n23 import ROOT, SEED

ART=ROOT/'artifacts'
CACHE=ART/'nov30_rare_demonstrations_joint_target'
REPORT=ROOT/'reports/nov23_matched_learning_curve/rare_demonstrations_joint_target_n30.json'
WEIGHT=ART/'pretrained/tabicl-classifier-v2-20260212.ckpt'
DIGEST='bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0'
NAME='proposal_n30_rare_demo_joint_target'
PRIMARY='paired_increments'
def odds(p):
    return logit(np.clip(p,.003,.997))


def target_model():
    import torch
    from tabicl import TabICLClassifier
    from full_roster_booking_validation_n23 import data
    torch.set_num_threads(2)
    assert hashlib.sha256(WEIGHT.read_bytes()).hexdigest()==DIGEST
    raw,y,g,fold=data()
    test=pd.read_csv(ROOT/'data/raw/test.csv',usecols=raw.columns)
    f=pd.concat([raw,test],ignore_index=True)
    x,family=design(f)
    known=x.copy()
    known['LeadingServiceFamily']=family.astype(str)
    n=len(y)
    parent=pd.read_csv(ART/'proposal_n29_cabin_basket_concordance/submission.csv')
    np.testing.assert_array_equal(parent.PassengerId,test.PassengerId)
    with np.load(ART/'nov26_surprise_sampled_foundation/aligned.npz') as z:
        np.testing.assert_array_equal(z['passenger'],f.PassengerId)
        # Every evaluated correction requires this disagreement; other rows are never eligible.
        eligible=(z['adjusted'][n:]>=.5)!=parent.Transported.to_numpy()
    q=n+np.flatnonzero(eligible)
    t=np.arange(n)
    assert not np.isin(g,test.PassengerId.str[:4]).any()
    def estimator():
        return TabICLClassifier(n_estimators=2,model_path=WEIGHT,allow_auto_download=False,device='cpu',
            batch_size=1,n_jobs=2,random_state=SEED,kv_cache=False,use_amp=False,use_fa3=False)
    CACHE.mkdir(exist_ok=True)
    for title,xt,target in [('joint',x,3*y.astype(int)+family[t]),('native',known,y)]:
        path=CACHE/f'test_{title}.npz'
        if not path.exists():
            model=estimator().fit(xt.iloc[t],target)
            p=model.predict_proba(xt.iloc[q])
            np.savez_compressed(path,ids=f.PassengerId.iloc[q].to_numpy(str),q=q,t=t,labels=target,p=p,digest=DIGEST)
        print('test',title,len(q),flush=True)


def read_test(ids,y,family,q):
    parts=[]
    for title,target in [('joint',3*y.astype(int)+family[:len(y)]),('native',y)]:
        with np.load(CACHE/f'test_{title}.npz') as z:
            for k,v in [('ids',ids[q]),('q',q),('t',np.arange(len(y))),('labels',target),('digest',DIGEST)]:
                np.testing.assert_array_equal(z[k],v)
            parts.append(z['p'])
    both=parts[0].reshape(-1,2,3)
    rows=np.arange(len(q))
    cond=both[rows,1,family[q]]/both[rows,:,family[q]].sum(1).clip(1.e-12)
    return np.c_[parts[1][:,1],both[:,1,:].sum(1),cond]


def decisions(b,conf,found,joint,valid):
    orient=np.where(b,-1.,1.)
    hard,uniform,full=(odds(found)*orient[:,None]).T
    direct,marginal,conditioned=(odds(joint)*orient[:,None]).T
    first=hard>0
    pair=first&(conditioned>0)&valid
    dh=hard-uniform
    dj=conditioned-direct
    return {'both_sources':pair,PRIMARY:pair&(dh>0)&(dj>0),
        'increments_exceed_parent':pair&(dh>0)&(dj>0)&((dh+dj)/2>conf),
        'both_controls_keep_parent':pair&(uniform<=0)&(direct<=0),
        'correction_to_full':pair&(hard>full)&(conditioned>marginal)}


def run(screen=False):
    from three_tied_releases_n30 import data
    from joint_booking_interactions_n30 import reach
    from age_hazard_evidence_n29 import count
    f,y,g,ids,folds,conf,base,masks,solo,same=data()
    n=len(y); groups=f.PassengerId.str[:4].to_numpy()
    blind=reach(f,y,ids,folds,conf,base,masks,solo,same)
    _,family=design(f.drop(columns=['Name','Transported'],errors='ignore'))
    with np.load(ART/'nov26_surprise_sampled_foundation/aligned.npz') as z:
        for k,v in [('passenger',ids),('fold',folds['random']),('y',y)]:np.testing.assert_array_equal(z[k],v)
        found=np.c_[z['adjusted'],z['uniform'],z['full']]
    for k in range(9):
        t=np.flatnonzero(folds['random']!=k)
        q=np.flatnonzero(folds['random']==k) if k<8 else np.arange(n,len(ids))
        with np.load(ART/'nov26_surprise_sampled_foundation'/f'fold{k}.npz') as z:
            for key,v in [('t',t),('q',q),('labels',y[t]),('passenger',ids[q]),('weight',DIGEST)]:np.testing.assert_array_equal(z[key],v)
            assert not np.isin(groups[q],groups[t]).any()
            assert np.isin(z['selected'],t).all() and np.isin(z['control'],t).all()
            np.testing.assert_allclose(z['adjusted'],found[q,0])
    out={};votes={}; bank={}
    for tag,fold in folds.items():
        b=base[tag]
        raw=np.full((len(f),3),.5)
        valid=np.r_[np.ones(n,bool),np.zeros(len(f)-n,bool)]
        for k in range(8):
            q=np.flatnonzero(fold==k); t=np.flatnonzero(fold!=k)
            with np.load(JOINT/f'{tag}_{k}.npz') as z:
                for name,val in [('t',t),('q',q),('ids',ids[q]),('target',3*y[t].astype(int)+family[t]),('digest',DIGEST)]:
                    np.testing.assert_array_equal(z[name],val)
                assert not np.isin(groups[q],groups[t]).any()
                raw[q]=z['p']
        if not screen:
            q=n+np.flatnonzero((found[n:,0]>=.5)!=b[n:])
            raw[q]=read_test(ids,y,family,q)
            valid[q]=True
        bank[tag]=raw
        wrong=b[:n]!=y
        out[tag]={}
        for name,mask in decisions(b,conf,found,raw,valid).items():
            for group,subset in [('all',np.ones(len(f),bool)),('solo',solo),('multi',~solo)]:
                use=mask&subset&same[tag]
                key=f'{name}_{group}'
                votes.setdefault(key,[]).append(use.copy())
                row={s:count(use[:n],m,wrong) for s,m in dict(all=masks[tag]['all'],new_orders=masks[tag]['new_orders'],old659=blind[:n]).items()}
                row['test']=None if screen else int(use[n:].sum())
                out[tag][key]=row
        print(tag,'primary',out[tag][PRIMARY+'_all'],out[tag][PRIMARY+'_solo'],flush=True)
    if screen:
        for k in out['random']:
            print(k,*[out[t][k]['all'] for t in out],flush=True)
        return
    joint={}
    for k,(a,b) in votes.items():
        np.testing.assert_array_equal(a[n:],b[n:])
        s=a&b
        known=masks['random']['all']&(base['random'][:n]==base['ordered'][:n])
        wrong=base['random'][:n]!=y
        joint[k]=dict(all=count(s[:n],known,wrong),new_orders=count(s[:n],known&masks['random']['new_orders'],wrong),
            old659=count(s[:n],known&blind[:n],wrong),test=int(s[n:].sum()))
    record=dict(source_comparison='An in-context neural learner oversamples outcomes that independent pilots predicted poorly; exact class acceptance odds are removed. Compare this with a class-matched uniform context. The second head learns a six-class joint target (Transported x service family), then conditions it on the measured retail/personal/tie family. Contrast with the same inputs and family as an ordinary binary predictor. The primary requires both neural probabilities to oppose the incumbent and each to improve upon its own binary or sampling control in that direction.',
        primary=PRIMARY,weight=DIGEST,parent='earliest scored 0.82534 ref59109605; eligibility requires agreement with both other tied releases',
        limitations='Original random whole-booking folds are unchanged for the surprise-trained model. The six-class and binary models both independently refit on random and contiguous whole-booking folds. The same labeled travelers underpin both comparisons. The test model fits the full training sample. Solo and multi were specified as descriptive strata; earlier local experiments had seen a benefit of joint targets for solo passengers.',
        results=out,repeated=joint)
    REPORT.write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['screen','test','report'])
    mode=parser.parse_args().stage
    if mode=='test':
        target_model()
    else:
        run(mode=='screen')
