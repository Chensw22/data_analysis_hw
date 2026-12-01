"""Use same-model held bookings to test whether neural neighbour evidence improves the leader."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from complete_joint_manifest_fields_d01 import manifest
from learn_neural_manifest_neighbours_d01 import OUT as PREDICTIONS, TAGS
from scored_missing_receipts_d01 import load
from transfer_receipt_sensitivity_to_leader_d01 import fit_offset

REPORT=ROOT/'reports/nov23_matched_learning_curve/calibrate_neural_neighbours_on_complete_records_d01.json'
OUT=ART/'dec01_calibrate_neural_neighbours_on_complete_records'
ARMS=('plain','with_random_contrast','with_local_contrast','with_both')


def run():
    ids,y,parent,known,later,common,quiet,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId)
    group=frame.PassengerId.str[:4].to_numpy()
    raw,_=manifest(frame)
    complete=np.isfinite(raw).all(1)
    charge=frame[FEES].gt(0).to_numpy()
    purchased=charge.any(1)
    mixed=charge[:,[0,3,4]].any(1)&charge[:,[1,2]].any(1)
    active=np.r_[known&~later,np.zeros(len(ids)-n,bool)] & complete
    assert not np.isin(group[active],group[:n][later]).any()
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as archive:
        np.testing.assert_array_equal(ids,archive['ids'])
        conf=archive['conf']
    wrong=parent[:n]!=y
    sign=np.where(parent,-1,1)
    def stats(mask):
        scopes=dict(all=known,common=known&common[:n],persistent=known&quiet[:n],late=later,
                    zero=known&~purchased[:n],mixed=known&mixed[:n])
        return {key:count(mask[:n],scope,wrong) for key,scope in scopes.items()} | {'test':int(mask[n:].sum())}
    results={}
    masks=[]
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        with np.load(PREDICTIONS/f'{tag}.npz') as archive:
            np.testing.assert_array_equal(ids,archive['ids'])
            fold=archive['fold']
            outputs=logit(archive['p'].clip(.005,.995))*sign[:,None,None]
        plain,local,random=outputs[:,:,:2].transpose(1,0,2)
        base=np.c_[conf,parent,purchased,mixed,plain]
        actual_change=local-plain
        control_change=random-plain
        designs=(base,np.c_[base,control_change],np.c_[base,actual_change],np.c_[base,control_change,actual_change])
        inner=allocation(group,tag+'neural-review',3)
        scores=np.full((len(ids),4),np.nan)
        for k in range(4):
            for j in range(3):
                train=np.flatnonzero(active&(fold==k)&(inner!=j))
                query=np.flatnonzero(complete&(fold==k)&(inner==j))
                assert not np.isin(group[train],group[query]).any()
                for i,design in enumerate(designs):
                    scores[query,i]=fit_offset(design,-conf,wrong,train,query)
        assert np.isfinite(scores[complete]).all()
        base,sham,real,both=(scores>0).T
        strategies=dict(real=real,further_supported=real&both&~base&~sham,real_only=real&~base&~sham)
        masks.append(strategies)
        local=known&complete[:n]
        results[tag]=dict(actions={key:stats(mask) for key,mask in strategies.items()},
                          brier=np.square(expit(scores[:n][local])-wrong[local,None]).mean(0).tolist())
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=scores,**strategies)
    repeat={key:np.stack([m[key] for m in masks]).sum(0)>=2 for key in masks[0]}
    results['repeated']={key:stats(mask) for key,mask in repeat.items()}
    REPORT.write_text(json.dumps(dict(reference=59199611, arms=ARMS, results=results,method=
        'Hold the trained neural model fixed within each of its original query splits. Learn an offset to '
        'the archived confidence using other earlier bookings in that split. Compare direct and neighbour '
        'outputs of a plain classifier with deviations caused by local and shuffled contrastive pairs. '
        'Only complete records are queried. Historical baselines and subgroup definitions reused research data.'
    ),indent=2)+'\n')
    print(results['repeated'])


if __name__=='__main__':
    with threadpool_limits(1):
        run()
