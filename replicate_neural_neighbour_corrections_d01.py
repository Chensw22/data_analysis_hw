"""Test the already defined local-versus-shuffled neural correction on two new partitions."""
import json
import subprocess

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from complete_joint_manifest_fields_d01 import manifest
from learn_neural_manifest_neighbours_d01 import OUT, TAGS as ORIGINAL
from scored_missing_receipts_d01 import load

TAGS = ('fresh-neural-48473', 'fresh-neural-86263')
REPORT = ROOT/'reports/nov23_matched_learning_curve/replicate_neural_neighbour_corrections_d01.json'


def run():
    ids,y,parent,known,later,same,quiet,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    raw,_=manifest(frame)
    complete=np.isfinite(raw).all(1)
    design=OUT/'replication_design.npz'
    with np.load(OUT/'design.npz') as archive:
        np.testing.assert_array_equal(archive['ids'],ids)
        np.testing.assert_array_equal(archive['y'],y)
        data={k:archive[k] for k in ['ids','y','x','group','early']}
    data['folds']=np.stack([allocation(data['group'],tag,4) for tag in TAGS])
    np.savez_compressed(design,tags=TAGS,**data)
    script=ROOT/'learn_neural_manifest_neighbours_d01.py'
    subprocess.run([str(ROOT/'.venv-neural/bin/python'),str(script),'worker',str(design)],check=True)
    wrong=parent[:n]!=y
    def stats(flag):
        areas=dict(all=known,persistent=known&quiet[:n],common=known&same[:n],late=later)
        return {name:count(flag[:n],mask,wrong) for name,mask in areas.items()} | {'test':int(flag[n:].sum())}
    masks=[]
    by_split={}
    for tag in ORIGINAL+TAGS:
        with np.load(OUT/f'{tag}.npz') as archive:
            np.testing.assert_array_equal(archive['ids'],ids)
            np.testing.assert_array_equal(archive['y'],y)
            plain,near,random=((archive['p'][:,:,2]>=.5)!=parent[:,None]).T
        candidate=complete&near&~plain&~random
        masks.append(candidate)
        by_split[tag]=stats(candidate)
    initial=np.stack(masks[:3]).sum(0)>=2
    with np.load(OUT/'actions.npz') as archive:
        np.testing.assert_array_equal(archive['distance_specific'],initial)
    fresh=np.stack(masks[3:])
    report=dict(reference=59199611, individual=by_split, initial=stats(initial),
        recovered_on_either_new_split=stats(initial&fresh.any(0)),
        recovered_on_both_new_splits=stats(initial&fresh.all(0)),
        at_least_three_of_five=stats(np.stack(masks).sum(0)>=3),
        method='Reuse the predetermined local contrastive decision rule on two different whole-booking '
               'partitions. Independent here refers to splitting and refitting, so each local label may '
               'be scored in all five partitions. Late bookings are never in a fit.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    run()
