"""Replicate and deploy joint age-stage and spending evidence at the held-booking training size."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from cabin_basket_champion_n29 import NAME as PARENT, source
from joint_booking_interactions_n30 import OUT as BOOKING
from learn_manifest_age_boundaries_n30 import fit as fit_age
from paired_view_interactions_n28 import matrices
from reconcile_age_stage_evidence_n30 import rules
from route_consensus_age_receipt_n30 import membership
from spending_eligibility_by_life_stage_n30 import fit as fit_bill
from three_tied_releases_n30 import data
from verify_zero_receipt_density_n29 import sha256, validate_submission, write

NAME='proposal_n30_paid_age_stage_corrections'
OUT=ART/'nov30_paid_age_stage_replication'
SEEDS=(31469,31517)


def features(f,solo):
    age=f.Age.fillna(-1).to_numpy(int)
    fee=f[FEES].fillna(0).to_numpy()
    pattern=(fee[:,[0,3,4]]>0).any(1).astype(int)+2*(fee[:,[1,2]]>0).any(1).astype(int)
    paid=pattern>0
    personal=paid&np.isin(fee.argmax(1),[0,3,4])
    traits=np.c_[paid,solo,f.CryoSleep.eq(True).fillna(False),f.VIP.eq(True).fillna(False),f.HomePlanet.eq('Europa').fillna(False)].astype(float)
    cat=pd.get_dummies(f[['HomePlanet','CryoSleep','Destination','VIP']].astype('string').fillna('?'),dtype=float).to_numpy()
    _,bill,berth,party=matrices(f)
    return (np.c_[cat,bill,berth,party],age,traits,np.c_[np.ones(len(f)),cat,solo,paid,personal]),(np.c_[cat,berth,party,f[FEES].isna()],age,traits,pattern)


def change(a,r,parent,conf,eligible):
    return rules(a,r,parent,conf)['combined_increment'] & eligible


def replay(z):
    p=z['parent']
    ballots=np.stack([change(a,r,p>=.5,z['conf'],z['eligible']) for a,r in zip(z['age'],z['receipt'])])
    flip=ballots.sum(0)>=int(z['minimum'])
    return np.where(flip,np.where(p==.5,np.nextafter(.5,0),1-p),p)


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same=data();n=len(y)
    af,bf=features(f,solo);groups=f.PassengerId.str[:4].to_numpy()
    eligible=(bf[1]>=0)&(bf[-1]>0)
    common=eligible&same['random']&same['ordered']&(base['random']==base['ordered'])
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);blind=z['blind']
    partitions=dict(folds)
    for seed in SEEDS:
        fold=np.empty(n,int)
        for k,(_,h) in enumerate(GroupKFold(8,shuffle=True,random_state=seed).split(g,groups=g)):fold[h]=k
        partitions[str(seed)]=fold
    OUT.mkdir(exist_ok=True)
    ballots=[];evals={};ta=[];tr=[]
    for tag,fold in partitions.items():
        test_fold=membership(groups[n:],tag,g,fold)
        a=np.zeros((len(ids),2,4));r=np.zeros((len(ids),2,2,2))
        for k in range(8):
            t=np.flatnonzero(fold!=k);h=np.flatnonzero((fold==k)&eligible[:n])
            q=n+np.flatnonzero((test_fold==k)&eligible[n:])
            samples=np.r_[h[:3] if tag in folds else h,q]
            assert not np.isin(groups[t],groups[samples]).any()
            path=OUT/f'{tag}_{k}.npz'
            if not path.exists():
                sa,_=fit_age(*af,y,groups,t,samples)
                sr=fit_bill(*bf,y,groups,t,samples)
                np.savez_compressed(path,ids=ids[samples],t=t,labels=y[t],a=sa,r=sr)
            with np.load(path) as z:
                for field,v in [('ids',ids[samples]),('t',t),('labels',y[t])]:np.testing.assert_array_equal(z[field],v)
                sa,sr=z['a'],z['r']
            if tag in folds:
                for folder,target,held in [('nov30_learn_manifest_age_boundaries',a,sa),('nov30_spending_eligibility_by_life_stage',r,sr)]:
                    with np.load(ART/folder/f'{tag}_{k}.npz') as z:
                        np.testing.assert_array_equal(z['t'],t)
                        positions=pd.Index(z['ids']).get_indexer(ids[h]);assert (positions>=0).all()
                        target[h]=z['scores'][positions]
                    np.testing.assert_allclose(target[h[:3]],held[:3],atol=1e-7)
            a[samples]=sa;r[samples]=sr
        ref=tag if tag in folds else 'random'
        proposal=change(a,r,base[ref],conf,eligible&same[ref])
        sign=base[ref][:n]!=y
        evals[tag]=dict(all=count(proposal[:n],masks[ref]['all'],sign),
            blind=count(proposal[:n],blind[:n],sign),test=int(proposal[n:].sum()))
        ballots.append(change(a,r,base['random'],conf,common));ta.append(a[n:]);tr.append(r[n:])
        print('fit',tag,evals[tag],flush=True)
    flags=np.stack(ballots);wrong=base['random'][:n]!=y
    options={}
    for minimum in range(1,5):
        flag=flags.sum(0)>=minimum
        summary={s:count(flag[:n],m,wrong) for s,m in dict(all=masks['random']['all'],six_unreached=blind[:n],new_orders=masks['random']['new_orders']).items()}
        summary.update(test=int(flag[n:].sum()),test_six_unreached=int((flag[n:]&blind[n:]).sum()))
        options[str(minimum)]=summary
    # The primary threshold was fixed after screening the original splits but before
    # obtaining either new split's decisions. Three and four votes are diagnostic.
    primary=options['2'];extra=[evals[str(s)]['all'] for s in SEEDS]
    net=lambda v:v['fixed']-v['harmed']
    select=bool(primary['test'] and net(primary['all'])>0 and sum(net(x) for x in extra)>=0)
    report=dict(partitions=evals,operators=options,selected=select,primary='At least two of the four differently trained estimates must support the paid, observed-age correction; calibrate deployment on the same training size. Require positive paired net and nonnegative total on the two additional refits. This is a transfer check on reused labels, not an independent estimate of final accuracy.')
    write(ROOT/'reports/nov23_matched_learning_curve/replicate_paid_age_stage_corrections_n30.json',report)
    print('operators',options,'selected',select,flush=True)
    if not select:return
    p,b,digest=source(PARENT,f.iloc[n:]);np.testing.assert_array_equal(b,base['random'][n:])
    dst=ART/NAME;dst.mkdir(exist_ok=True);model=dst/'inputs.npz'
    packet=dict(parent=p,ids=ids[n:],age=np.stack(ta),receipt=np.stack(tr),conf=conf[n:],eligible=common[n:],minimum=2)
    np.savez_compressed(model,**packet);pred=replay(packet)
    with np.load(model) as z:again=replay(z)
    np.testing.assert_array_equal(again,pred);np.testing.assert_array_equal((pred>=.5)!=b,flags[:,n:].sum(0)>=2)
    csv=dst/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=pred>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=pred,reload_probability=again)).to_csv(dst/'test_probabilities.csv',index=False)
    check=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert not any(json.loads(v.read_text()).get('file_sha256')==check['sha256'] for v in (ROOT/'reports').glob('*/online_attempts/*.json'))
    version=NAME.removeprefix('proposal_')
    for folder in (dst,ROOT/'reports'/NAME):
        write(folder/'manifest.json',dict(**check,version=version,training_rows=n,parents={PARENT:digest},changed=primary['test'],model_sha256=sha256(model),reload_difference=0))
        write(folder/'selection.json',dict(version=version,**report))


if __name__=='__main__':
    with threadpool_limits(2):run()
