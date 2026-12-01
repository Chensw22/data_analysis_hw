"""Check two receipt reconstruction methods using more early training orders."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from complete_joint_manifest_fields_d01 import manifest
from integrate_conditional_bill_distributions_d01 import predict_fold
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load
from train_on_reconstructed_receipts_d01 import OUT as BEFORE, TAGS, fold_fit

OUT=ART/'dec01_replicate_reconstructed_receipt_training'
REPORT=ROOT/'reports/nov23_matched_learning_curve/replicate_reconstructed_receipt_training_d01.json'
NEW=('filled-refit-82567','filled-refit-12647')


def run():
    ids,y,base,known,later,common,quiet,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/a) for a in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    groups=frame.PassengerId.str[:4].to_numpy()
    raw,levels=manifest(frame)
    peer=matrices(frame)[-1]
    eligible=(~np.isfinite(raw[:,-5:])).any(1)
    early=~np.isin(groups[:n],np.unique(groups[:n][later]))
    wrong=y!=base[:n]
    scopes=dict(all=known,common=known&common[:n],persistent=known&quiet[:n],late=later)
    def stats(flag):
        return {name:count(flag[:n],mask,wrong) for name,mask in scopes.items()}|{'test':int(flag[n:].sum())}
    earlier=[]
    for tag in TAGS:
        with np.load(BEFORE/f'{tag}.npz') as archive:
            np.testing.assert_array_equal(archive['ids'],ids)
            np.testing.assert_array_equal(archive['y'],y)
            earlier.append(archive['independently_supported'])
    prior=np.stack(earlier).sum(0)>=2
    OUT.mkdir(exist_ok=True)
    results={}
    fresh=[]
    for tag in NEW:
        fold=allocation(groups,tag,6)
        inner=allocation(groups,tag+'augment',2)
        selected=np.zeros(len(ids),bool)
        for k in range(6):
            train=np.flatnonzero(early&(fold[:n]!=k))
            query=np.flatnonzero(eligible&(fold==k))
            p,_=predict_fold(raw,levels,peer,groups,y,train,query,12841+k)
            refit=fold_fit(raw,levels,peer,groups,y,train,query,inner,31219+k)
            selected[query]=((refit[:,0]>=.5)==base[query])&((refit[:,2]>=.5)!=base[query])&((p[:,2]>=.5)!=base[query])
        fresh.append(selected)
        results[tag]=dict(all=stats(selected),on_earlier=stats(selected&prior))
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,supported=selected)
    repeated=np.stack(fresh)
    policies=dict(original=prior, at_least_one=prior&repeated.any(0), both=prior&repeated.all(0),
                  majority_of_five=np.stack([*earlier,*fresh]).sum(0)>=3)
    report=dict(reference=59199611,replays=results,policies={name:stats(v) for name,v in policies.items()},
                method='Repeat a predefined consensus of conditional charge reconstruction at prediction time '
                       'and training on four reconstructed datasets. Same native-model comparison, labels, '
                       'and fixed vote policy. Refit two new whole-order splits with six folds rather than '
                       'four and exclude every reserved later booking. These are replications of training '
                       'splits, not independent observations of passenger outcomes.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(OUT/'actions.npz',ids=ids,y=y,parent=base,**policies)
    print(report,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
