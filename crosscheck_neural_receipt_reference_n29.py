"""Compare independent receipt-based and neural objections on the same passengers."""
import json

import numpy as np

from age_hazard_evidence_n29 import ROOT, count
from complementary_error_coverage_n29 import load,votes
from coupled_service_champion_n29 import data
from integrated_receipt_reference_n29 import policies
from neural_receipt_expectation_n29 import opinions, status


def decisions(raw,opinion,b,conf):
    flip=policies(raw,b,conf)['over_direct']
    marginal,conditional=(opinion*np.where(b,-1.,1.)[:,None]).T
    return dict(neural_confirms=flip & (conditional>0), two_changes=flip & (conditional>0) & (marginal<=0),
                two_neural_votes=flip & (conditional>0) & (marginal>0),
                to_transported_with_support=flip & ~b & (conditional>0))


def run():
    frame,y,g,ids,folds,conf,parent,masks,_=data()
    labels,_=status(frame,ids,y)
    n=len(y)
    result={}
    for tag,fold in folds.items():
        b=parent[tag]
        opinion=opinions(tag,fold,ids,labels,y)
        raw=load('integrated_receipt_reference',tag,ids,y)
        oppose=(load('paired_training_perturbations',tag,ids,y)>=.5)!=b[:,None,None]
        missed=masks[tag]['hard'] & ~votes(tag,ids,y,b)[:n].any(1)
        scopes=dict(masks[tag],unreached=missed,still_wrong_in_every_training_repeat=missed & ~oppose[:n].any((1,2)))
        rows={}
        for key,flag in decisions(raw,opinion,b,conf).items():
            row={s:count(flag[:n],m,b[:n]!=y) for s,m in scopes.items()}
            row['test']=int(flag[n:].sum())
            rows[key]=row
        result[tag]=rows
        print(tag,[(k,v['all'],v['unreached'],v['test']) for k,v in rows.items()],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/crosscheck_neural_receipt_reference.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    run()
