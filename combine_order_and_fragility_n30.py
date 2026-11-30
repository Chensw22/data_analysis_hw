"""Check whether two distinct kinds of counterevidence identify the same recoverable cases."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from joint_booking_interactions_n30 import OUT as BOOKING
from map_broad_rescue_overlap_n30 import restore
from three_tied_releases_n30 import data


def rules(risk,field,parent,confidence):
    ctx,pair,shuffled,marginal=risk.T
    orig,actual,fake=field.mean(1).T*np.where(parent,-1.,1.)
    agree=(pair>0)&(actual>0)
    rank_move=pair-ctx
    local_move=actual-orig
    both=agree&(rank_move>0)&(local_move>0)
    return dict(agree=agree,independent_increments=both,confirm_against_placebos=both&(pair>shuffled)&(actual>fake),
        sum_over_margin=both&(local_move+rank_move>confidence),new_in_both=agree&(ctx<=0)&(orig<=0),
        new_over_all=agree&(ctx<=0)&(orig<=0)&(shuffled<=0)&(fake<=0)&(marginal<=0))


def run():
    f,y,g,ids,folds,conf,base,masks,_,same=data();n=len(y)
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);blind=z['blind']
    predictions={};report={}
    for tag,fold in folds.items():
        with np.load(ART/'nov30_order_of_model_confidence'/f'{tag}.npz') as z:
            np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
            risk=z['risks']
        fields=restore('nov30_matched_field_decision_fragility',tag,fold,ids,y,np.ones(len(ids),bool))
        base_ok=base[tag]
        ans={k:v & same[tag] for k,v in rules(risk,fields,base_ok,conf).items()}
        predictions[tag]=ans
        report[tag]={k:{'all':count(v[:n],masks[tag]['all'],base_ok[:n]!=y),
                        'six_unreached':count(v[:n],blind[:n],base_ok[:n]!=y),
                        'fresh':count(v[:n],masks[tag]['new_orders'],base_ok[:n]!=y),
                        'test':int(v[n:].sum())} for k,v in ans.items()}
    wrong=base['random'][:n]!=y
    known=masks['random']['all']&(base['random'][:n]==base['ordered'][:n])
    combined={}
    for name,a in predictions['random'].items():
        stable=a&predictions['ordered'][name]
        combined[name]=dict(all=count(stable[:n],known,wrong),six_unreached=count(stable[:n],blind[:n],wrong),
                            new_orders=count(stable[:n],known&masks['random']['new_orders'],wrong),test=int(stable[n:].sum()))
    print(report,combined,flush=True)
    report['both_protocols']=combined
    report['method']='Compare the rank-based error readout and the classifier using sensitivity to matched field substitutions. The former outputs error log odds; the latter outputs outcome log odds oriented against the incumbent. Aggregate exact paired changes, including repeated decisions on the same booking. The historical raw-model scores are shared across calibration protocols.'
    (ROOT/'reports/nov23_matched_learning_curve/combine_order_and_fragility_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
