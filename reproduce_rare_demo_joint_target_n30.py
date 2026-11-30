"""Retrain surprise-aware TabICL on the same contiguous booking split as the joint-target head."""
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from rare_demonstrations_joint_target_n30 import ART,CACHE,ROOT,JOINT,DIGEST,REPORT,NAME,odds


def fit():
    import torch
    from tabicl_routed_context_n23 import infer
    from surprise_sampled_foundation_n26 import selection
    from price_implied_deck_n26 import build_features
    from matched_state_context_n26 import inputs
    from booking_block_teacher_n26 import design,split_teachers
    torch.set_num_threads(2)
    f,y,g,_,_=inputs()
    n=len(y);ids=f.PassengerId.to_numpy(str)
    x,_=design(f,g)
    fine=build_features(f,g)['fine']
    for k in range(8):
        with np.load(JOINT/f'ordered_{k}.npz') as bank:
            t=bank['t'];outerq=bank['q'];raw=bank['p']
        # When the jointly trained and binary heads agree, both controlled crossings
        # cannot occur under either direction of the incumbent. Only predict the rest.
        q=outerq[(raw[:,0]>=.5)!=(raw[:,2]>=.5)]
        assert not np.isin(g[t],g[q]).any()
        path=CACHE/f'ordered_surprise_{k}.npz'
        if not path.exists():
            with threadpool_limits(1):
                soft,outer,inner=split_teachers(x,y,g,t,q,1384+k)
            for j in range(3):
                assert not np.isin(g[t[inner!=j]],np.r_[g[t[inner==j]],g[q]]).any()
            bank=np.array([int.from_bytes(hashlib.sha256(('surprise:'+s).encode()).digest()[:2],'big')%3 for s in g[q]])
            pilot=np.full(len(f),np.nan)
            pilot[t]=soft.mean(1)
            pilot[q]=outer[bank,np.arange(len(q))].mean(1)
            sel0,sel1=selection(pilot)
            rng=np.random.default_rng(8312+k)
            sel=t[rng.random(len(t))<np.where(y[t],sel1[t],sel0[t])]
            ctrl=np.sort(np.concatenate([rng.choice(t[y[t]==v],size=(y[sel]==v).sum(),replace=False) for v in (False,True)]))
            assert np.array_equal(np.bincount(y[sel].astype(int)),np.bincount(y[ctrl].astype(int)))
            frac=[(y[ctrl]==v).sum()/(y[t]==v).sum() for v in (False,True)]
            predictors=fine.assign(pilot_probability=pilot)
            a=infer(predictors,y,sel,q,3103+k)
            c=infer(predictors,y,ctrl,q,3103+k)
            # Match the clipped logit formula in the original sample-odds correction.
            from scipy.special import logit
            corrected=expit(logit(a.clip(1.e-8,1-1.e-8))+np.log(sel0[q]/sel1[q]))
            uniform=expit(logit(c.clip(1.e-8,1-1.e-8))+np.log(frac[0]/frac[1]))
            np.savez_compressed(path,t=t,q=q,labels=y[t],ids=ids[q],sel=sel,ctrl=ctrl,raw=a,adjusted=corrected,uniform=uniform,digest=DIGEST)
        print('ordered complete',k,len(q),flush=True)


def crossing(s):
    # Column order: adjusted demonstrations, uniform demonstrations, direct joint-family
    # binary head, multi-class probability conditioned on the observed service family.
    hard,ordinary,native,joint=s.T>=.5
    return (hard==joint)&(hard!=ordinary)&(hard!=native)


def replay(data):
    p=data['parent']
    s=data['probabilities']
    change=data['eligible']&crossing(s)&((s[:,0]>=.5)!=(p>=.5))
    return np.where(change,np.where(p==.5,np.nextafter(.5,0),1-p),p)


def assess():
    from cabin_basket_champion_n29 import NAME as PARENT, source
    from three_tied_releases_n30 import data
    from joint_booking_interactions_n30 import reach
    from joint_service_family_tabicl_n29 import design
    from rare_demonstrations_joint_target_n30 import read_test
    from age_hazard_evidence_n29 import count
    from verify_zero_receipt_density_n29 import sha256,validate_submission,write
    f,y,g,ids,folds,conf,base,masks,solo,same=data();n=len(y)
    old=reach(f,y,ids,folds,conf,base,masks,solo,same)
    _,family=design(f.drop(columns=['Name','Transported'],errors='ignore'))
    with np.load(ART/'nov26_surprise_sampled_foundation/aligned.npz') as z:
        np.testing.assert_array_equal(z['passenger'],ids)
        adjusted=z['adjusted'];uniform=z['uniform']
    records={}; flags={}
    for tag,fold in folds.items():
        b=base[tag]; scores=np.full((len(f),4),.5)
        for k in range(8):
            q=np.flatnonzero(fold==k);t=np.flatnonzero(fold!=k)
            with np.load(JOINT/f'{tag}_{k}.npz') as v:
                np.testing.assert_array_equal(v['q'],q)
                np.testing.assert_array_equal(v['t'],t)
                j=v['p']
            scores[q,2:]=j[:,[0,2]]
            if tag=='random':
                scores[q,:2]=np.c_[adjusted[q],uniform[q]]
            else:
                query=q[(j[:,0]>=.5)!=(j[:,2]>=.5)]
                with np.load(CACHE/f'ordered_surprise_{k}.npz') as z:
                    for key,val in [('t',t),('q',query),('labels',y[t]),('ids',ids[query]),('digest',DIGEST)]:np.testing.assert_array_equal(z[key],val)
                    scores[query,:2]=np.c_[z['adjusted'],z['uniform']]
        tq=n+np.flatnonzero((adjusted[n:]>=.5)!=b[n:])
        ts=read_test(ids,y,family,tq)
        scores[tq]=np.c_[adjusted[tq],uniform[tq],ts[:,0],ts[:,2]]
        act=same[tag]&((scores[:,0]>=.5)!=b)&crossing(scores)
        err=b[:n]!=y
        flags[tag]=act
        records[tag]=dict(all=count(act[:n],masks[tag]['all'],err),new_orders=count(act[:n],masks[tag]['new_orders'],err),
            old659=count(act[:n],old[:n],err),test=int(act[n:].sum()),old659_test_scope=int((act[n:]&old[n:]).sum()))
        print(tag,records[tag],flush=True)
    np.testing.assert_array_equal(flags['random'][n:],flags['ordered'][n:])
    repeat=flags['random']&flags['ordered']
    ref=base['random'];bad=ref[:n]!=y
    know=masks['random']['all']&(base['random'][:n]==base['ordered'][:n])
    records['repeat']=dict(all=count(repeat[:n],know,bad),new_orders=count(repeat[:n],know&masks['random']['new_orders'],bad),
                          old659=count(repeat[:n],know&old[:n],bad),test=int(repeat[n:].sum()))
    doc=json.loads(REPORT.read_text())
    doc['fully_retrained_controlled_crossing']=records
    doc['replication_details']='Both TabICL objectives, the three nested pilot teachers and both demonstration sampling supports are now retrained on eight contiguous whole-booking folds. This follow-up was selected from five previously reported variants after comparing their local outcomes. No new identities or cutoffs were selected.'
    write(REPORT,doc)
    def net(row):return row['fixed']-row['harmed']
    if any(net(records[tag]['all'])<=0 for tag in ('random','ordered','repeat')) or records['repeat']['test']==0:return
    p,b,digest=source(PARENT,f.iloc[n:])
    np.testing.assert_array_equal(b,ref[n:])
    dst=ART/NAME;dst.mkdir(exist_ok=True)
    packet=dict(parent=p,ids=ids[n:],probabilities=scores[n:],eligible=same['random'][n:])
    model=dst/'inputs.npz';np.savez_compressed(model,**packet)
    forecast=replay(packet)
    with np.load(model) as saved:again=replay(saved)
    np.testing.assert_array_equal(forecast,again)
    np.testing.assert_array_equal(forecast>=.5,b^repeat[n:])
    csv=dst/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=forecast>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=forecast,reload_probability=again)).to_csv(dst/'test_probabilities.csv',index=False)
    check=validate_submission(csv,ROOT/'data/raw/test.csv')
    duplicate=any(json.loads(v.read_text()).get('file_sha256')==check['sha256'] for v in (ROOT/'reports').glob('*/online_attempts/*.json'))
    assert not duplicate
    for d in (dst,ROOT/'reports'/NAME):
        d.mkdir(exist_ok=True)
        write(d/'manifest.json',dict(**check,version=NAME.removeprefix('proposal_'),parents={PARENT:digest},model_sha256=sha256(model),
                                     changed=int(repeat[n:].sum()),reload_difference=0,training_rows=n))
        write(d/'selection.json',dict(version=NAME.removeprefix('proposal_'),rule='both_controls_keep_parent_all',replication=records,
                                     limitation=doc['replication_details']))
    print('frozen',check,flush=True)


if __name__=='__main__':
    import sys
    if sys.argv[1]=='fit':fit()
    else:assess()
