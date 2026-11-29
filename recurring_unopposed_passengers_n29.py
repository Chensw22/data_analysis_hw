"""Count the same stubborn passengers across both protocols, including repeated false objections."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ROOT,FEES
from complementary_error_coverage_n29 import load,votes
from coupled_service_champion_n29 import data
from integrated_receipt_reference_n29 import policies
from neural_receipt_expectation_n29 import opinions,status


def run():
    f,y,g,ids,folds,conf,base,masks,solo=data()
    n=len(y)
    lab,_=status(f,ids,y)
    core,wrong,alarms={},{},{}
    for tag,fold in folds.items():
        b=base[tag]
        original=masks[tag]['hard'] & ~votes(tag,ids,y,b)[:n].any(1)
        replicas=load('paired_training_perturbations',tag,ids,y)[:n]
        core[tag]=original & ((replicas>=.5)==b[:n,None,None]).all((1,2))
        wrong[tag]=b[:n]!=y
        receipt=load('integrated_receipt_reference',tag,ids,y)
        neural=opinions(tag,fold,ids,lab,y)
        ranks=load('honest_manifest_spend_percentiles',tag,ids,y)
        alarms[tag]=dict(receipt_reference=policies(receipt,b,conf)['recalibrated'][:n],
                         neural_receipt=((neural[:n,1]>=0)!=b[:n]),
                         contextual_ranks=((ranks[:n,:,1]>=0)!=b[:n,None]).all(1))
    shared=core['random'] & core['ordered'] & (base['random'][:n]==base['ordered'][:n])
    wrong_both=shared & wrong['random']
    right_both=shared & ~wrong['random']
    assert np.array_equal(wrong_both,shared & wrong['ordered'])
    counts=lambda mask:dict(passengers=int(mask.sum()),errors=int((mask&wrong_both).sum()),correct=int((mask&right_both).sum()))
    result=dict(random_errors=int((core['random'] & wrong['random']).sum()),
                ordered_errors=int((core['ordered'] & wrong['ordered']).sum()),common=counts(shared))
    family=f.iloc[:n][FEES].gt(0)
    paying=family.any(axis=1).to_numpy()
    result['profiles']={}
    for name,group in [('solo_without_positive',solo[:n] & ~paying),('solo_paying',solo[:n] & paying),
                       ('group_without_positive',~solo[:n] & ~paying),('group_paying',~solo[:n] & paying)]:
        result['profiles'][name]=counts(shared&group)
    result['new_model_objections']={}
    repeat=[]
    for name in alarms['random']:
        union=alarms['random'][name]|alarms['ordered'][name]
        both=alarms['random'][name]&alarms['ordered'][name]
        result['new_model_objections'][name]=dict(either=counts(shared&union),both=counts(shared&both))
        repeat.append(both)
    result['any_repeated_objection']=counts(shared&np.logical_or.reduce(repeat))
    result['any_two_repeated_objections']=counts(shared&(np.stack(repeat).sum(0)>=2))
    within=[np.logical_or.reduce(list(alarms[tag].values())) for tag in ('random','ordered')]
    result['unopposed_in_all_new_models_both_protocols']=counts(shared&~(within[0]|within[1]))
    print(json.dumps(result,indent=2))
    (ROOT/'reports/nov23_matched_learning_curve/recurring_unopposed_passengers.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
