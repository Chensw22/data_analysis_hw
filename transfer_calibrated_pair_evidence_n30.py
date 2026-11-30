"""Transfer only the extra log odds from field interactions to the scored incumbent decision."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count
from calibrate_broad_pair_experts_n30 import OUT as CAL
from export_mixed_service_identity_evidence_n30 import paired_order_uncertainty
from tabicl_pair_evidence_n30 import OUT as NEURAL,TAGS

OUT=ART/'nov30_transfer_calibrated_pair_evidence'
REPORT=ROOT/'reports/nov23_matched_learning_curve/transfer_calibrated_pair_evidence_n30.json'


def evaluate(values,direction,margin,agree):
    raw,full,context=(values*direction[:,None]).T
    shared=np.minimum(full-raw,context-raw)
    pooled=.5*(full+context)-raw
    return {k:v&agree for k,v in dict(shared_shift=shared>margin, pooled_shift=pooled>margin,
            supported=(shared>margin)&(np.minimum(full,context)>0),
            calibrator_contrast=(context-full>margin)&(context>0)&(context>raw),
            consensus_crossing=(pooled>margin)&(raw<=0)&(np.minimum(full,context)>0)).items()}


def run():
    with np.load(NEURAL/'reference.npz') as z:
        ids=z['ids'];y=z['y'];b=z['incumbent'];agree=z['eligible'];conf=z['conf']
        masks={k:z[k] for k in ['all','later','persistent']}
    with np.load(ART/'nov30_complete_dissent_panel/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);scope=z['scope512']
    n=len(y);direction=np.where(b,-1.,1.);groups=np.array([v[:4] for v in ids[:n]])
    plans={}
    for tag in TAGS:
        with np.load(CAL/f'{tag}.npz') as z:
            np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
            plans[tag]=evaluate(z['logits'],direction,conf,agree)
    branches=list(plans.values())
    plans['majority']={k:np.stack([v[k] for v in branches]).sum(0)>=2 for k in branches[0]}
    def record(v):
        return dict(**{k:count(v[:n],m,y!=b[:n]) for k,m in masks.items()},test=int(v[n:].sum()),
            test_in_scope=int((v[n:]&scope[n:]).sum()),
            cluster_interval=paired_order_uncertainty(groups,masks['all'],v[:n],y!=b[:n])['descriptive_95_percent_interval'])
    report={tag:{k:record(v) for k,v in table.items()} for tag,table in plans.items()}
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,scope=scope,eligible=agree,
                        **{k:np.stack([v[k] for v in branches]) for k in branches[0]})
    report['method']='Keep the scored incumbent decision and its frozen proxy log odds. Transfer only the difference '
    report['method']+='between a calibrated expert with field-pair data and the same calibration without those data. '
    report['method']+='Evaluate average and minimum evidence, including both augmented experts predicting the changed label.'
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(report['majority'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
