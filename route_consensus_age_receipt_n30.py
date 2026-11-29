"""Deploy the held-booking fits at their validated training size and compare the same four votes per person."""
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count
from audit_shared_failure_directions_n29 import test_consensus
from cabin_basket_champion_n29 import NAME as PARENT,source
from joint_receipt_kernel_density_n30 import fit as receipt_fit
from matched_age_response_surface_n30 import design,fit as age_fit
from paired_view_interactions_n28 import matrices
from remaining_shared_misses_after_panels_n29 import repeated_objections
from tied_cabin_age_releases_n29 import data
from tilted_learning_paths_n29 import split_test
from verify_consensus_age_receipt_n30 import SEEDS,edit
from verify_zero_receipt_density_n29 import sha256,validate_submission,write

NAME='proposal_n30_routed_consensus_age_receipt'
OUT=ART/'nov30_routed_consensus_age_receipt'


def membership(groups,mode,train_groups,fold):
    if mode in ('random','ordered'):
        return split_test(groups,mode,train_groups,fold)
    return np.array([int.from_bytes(hashlib.sha256((mode+'-'+g).encode()).digest()[:4],'big')%8 for g in groups])


def replay(packet):
    p=packet['parent']
    votes=np.stack([edit(a,r,p>=.5,packet['conf'],packet['eligible'])
                    for a,r in zip(packet['age'],packet['receipt'])])
    change=votes.sum(0)>=int(packet['minimum'])
    return np.where(change,np.where(p==.5,np.nextafter(.5,0),1-p),p)


def run():
    f,y,g,ids,two,conf,base,masks,solo,same=data();n=len(y)
    groups=f.PassengerId.str[:4].to_numpy()
    x,age,cell,main,varying,_=design(f)
    reg,_,berth,party=matrices(f)
    features=np.c_[reg,berth,party];fees=np.log1p(f[FEES].to_numpy())
    core,older=repeated_objections(f,y,ids,two,conf,base,masks,solo,same)
    hard=test_consensus(f,y,ids)
    eligible=np.r_[core,hard&same['random'][n:]]&f.Age.notna().to_numpy()
    folds=dict(two)
    for seed in SEEDS:
        fold=np.empty(n,int)
        for k,(_,h) in enumerate(GroupKFold(8,shuffle=True,random_state=seed).split(g,groups=g)):fold[h]=k
        folds[str(seed)]=fold
    OUT.mkdir(exist_ok=True)
    votes=[];test_age=[];test_receipt=[]
    ref=base['random']
    for tag,fold in folds.items():
        test_fold=membership(groups[n:],tag,g,fold)
        a_all=np.zeros((len(ids),4));r_all=np.zeros((len(ids),2,2))
        for k in range(8):
            t=np.flatnonzero(fold!=k)
            h=np.flatnonzero((fold==k)&eligible[:n])
            q=n+np.flatnonzero((test_fold==k)&eligible[n:])
            if tag in two:
                original=np.flatnonzero(fold==k)
                folder_a=ART/'nov30_matched_age_response_surface'/f'{tag}_{k}.npz'
                folder_r=ART/'nov30_joint_receipt_kernel_density'/f'{tag}_{k}.npz'
                with np.load(folder_a) as za,np.load(folder_r) as zr:
                    for z in [za,zr]:
                        np.testing.assert_array_equal(z['t'],t)
                        np.testing.assert_array_equal(z['ids'],ids[original])
                    a_all[h]=za['scores'][np.searchsorted(original,h)]
                    r_all[h]=zr['scores'][np.searchsorted(original,h)]
            else:
                folder=ART/'nov30_consensus_age_receipt_replication'/f'{tag}_{k}.npz'
                with np.load(folder) as z:
                    np.testing.assert_array_equal(z['t'],t)
                    idx=pd.Index(z['ids']).get_indexer(ids[h])
                    assert (idx>=0).all()
                    a_all[h],r_all[h]=z['a'][idx],z['r'][idx]
            cache=OUT/f'{tag}_{k}.npz'
            if not cache.exists():
                # Recompute a sample of held passengers with the test bookings. Confirm the
                # two terms used by the rule are unchanged by the composition of the query set.
                query=np.r_[h[:4],q]
                a=age_fit(x,age,cell,main,varying,y,groups,t,query)
                r=receipt_fit(features,fees,y,groups,t,query)
                np.testing.assert_allclose(a[:4,:2],a_all[h[:4],:2],atol=1e-7)
                np.testing.assert_allclose(r[:4],r_all[h[:4]],atol=1e-7)
                np.savez_compressed(cache,t=t,ids=ids[q],labels=y[t],a=a[4:],r=r[4:])
            with np.load(cache) as z:
                for key,val in [('t',t),('ids',ids[q]),('labels',y[t])]:
                    np.testing.assert_array_equal(z[key],val)
                a_all[q],r_all[q]=z['a'],z['r']
        vote=edit(a_all,r_all,ref,conf,eligible)
        votes.append(vote);test_age.append(a_all[n:]);test_receipt.append(r_all[n:])
        print(tag,count(vote[:n],core,ref[:n]!=y),int(vote[n:].sum()),flush=True)
    votes=np.stack(votes)
    result={}
    wrong=ref[:n]!=y
    for k in (1,2,3,4):
        flag=votes.sum(0)>=k
        result[str(k)]={s:count(flag[:n],m,wrong) for s,m in dict(masks['random'],persistent=core&~older.any(1)).items()}
        result[str(k)]['test']=int(flag[n:].sum())
        result[str(k)]['omit_one_partition']={}
        for j,tag in enumerate(folds):
            surviving=(votes.sum(0)-votes[j])>=k
            result[str(k)]['omit_one_partition'][tag]=count(surviving[:n],core,wrong)
    science=dict(results=result,method='The original full-training test fit made no change. Each test booking here is routed to one actual held-booking-size fit in each of four validation partitions, with identical model training sizes for validation and deployment. The same per-person vote aggregation is evaluated across 6,965 historically unanimous validation passengers; their original labels have been reused. Test membership uses only order number and partition identifier.',
                 selection='After comparing coverage of one and two required objections, prefer the locally larger net gain among these wider rules. Check net gain stays positive after removing each training partition, and confirm that deployment would change predictions. This is exploratory selection on reused labels.')
    write(ROOT/'reports/nov23_matched_learning_curve/routed_consensus_age_receipt_n30.json',science)
    print(result,flush=True)
    def net(row):
        return row['fixed']-row['harmed']
    valid=[k for k in (1,2) if result[str(k)]['test'] and net(result[str(k)]['all'])>0
           and all(net(row)>0 for row in result[str(k)]['omit_one_partition'].values())]
    minimum=max(valid,key=lambda k:net(result[str(k)]['all']),default=None)
    if minimum is None:return
    p,b,digest=source(PARENT,f.iloc[n:])
    np.testing.assert_array_equal(b,ref[n:])
    packet=dict(parent=p,ids=ids[n:],age=np.stack(test_age),receipt=np.stack(test_receipt),conf=conf[n:],eligible=eligible[n:],minimum=minimum)
    dst=ART/NAME;dst.mkdir(exist_ok=True)
    model=dst/'inputs.npz';np.savez_compressed(model,**packet)
    pred=replay(packet)
    with np.load(model) as z:again=replay(z)
    np.testing.assert_array_equal(pred,again)
    np.testing.assert_array_equal(pred>=.5,b^(votes[:,n:].sum(0)>=minimum))
    csv=dst/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=pred>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=pred,reload_probability=again)).to_csv(dst/'test_probabilities.csv',index=False)
    check=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert not any(json.loads(v.read_text()).get('file_sha256')==check['sha256'] for v in (ROOT/'reports').glob('*/online_attempts/*.json'))
    version=NAME.removeprefix('proposal_')
    for folder in (dst,ROOT/'reports'/NAME):
        write(folder/'manifest.json',dict(**check,version=version,training_rows=n,parents={PARENT:digest},model_sha256=sha256(model),changed=result[str(minimum)]['test'],reload_difference=0))
        write(folder/'selection.json',dict(version=version,minimum=minimum,**science))
    print(check,flush=True)


if __name__=='__main__':
    with threadpool_limits(2):run()
