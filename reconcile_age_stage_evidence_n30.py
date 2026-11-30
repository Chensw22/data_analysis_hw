"""Cross-check the discriminative age effect with an outcome-conditional model of spending eligibility."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import FEES, ROOT, count
from joint_booking_interactions_n30 import OUT as BOOKING
from map_broad_rescue_overlap_n30 import restore
from three_tied_releases_n30 import data


def rules(age,receipt,parent,conf):
    sign=np.where(parent,-1.,1.)
    prior,equal,hist,profile=age.mean(1).T*sign
    simple,joint=receipt.mean(1)[:,1,:].T*sign
    et,ej=receipt.mean(1)[:,0,:].T*sign
    age_delta=np.minimum(hist,profile)-np.maximum(prior,equal)
    interact=joint-simple
    agree=(profile>0)&(hist>0)&(joint>0)
    both=agree&(age_delta>0)&(interact>0)
    return dict(agree=agree,positive_increments=both,combined_increment=both&(age_delta+interact>conf),
        separate_controls=both&(interact>ej-et)&(age_delta+interact>conf),
        age_boundary_crosses=agree&(prior<=0)&(equal<=0),
        age_and_spend_cross=agree&(prior<=0)&(equal<=0)&(simple<=0))


def run():
    f,y,g,ids,folds,conf,base,masks,_,same=data();n=len(y)
    age=f.Age.to_numpy()
    paid=f[FEES].gt(0).any(axis=1).to_numpy()
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);blind=z['blind']
    known=np.ones(len(ids),bool)
    regions={'all':known,'unbilled':~paid,'paid':paid,'under13':age<13,'six_unreached':blind}
    report={};edits={}
    for tag,fold in folds.items():
        a,r=[restore('nov30_'+k,tag,fold,ids,y,known) for k in ('learn_manifest_age_boundaries','spending_eligibility_by_life_stage')]
        p=base[tag]
        ans={k:v&np.isfinite(age)&same[tag] for k,v in rules(a,r,p,conf).items()};edits[tag]=ans
        rows={}
        for key,flag in ans.items():
            rows[key]={}
            for s,m in regions.items():
                selected=flag&m
                rows[key][s]=dict(all=count(selected[:n],masks[tag]['all'],p[:n]!=y),
                    fresh=count(selected[:n],masks[tag]['new_orders'],p[:n]!=y),test=int(selected[n:].sum()))
        report[tag]=rows
    repeated={}
    for k,a in edits['random'].items():
        flag=a&edits['ordered'][k]
        seen=masks['random']['all']&(base['random'][:n]==base['ordered'][:n])
        repeated[k]={s:dict(all=count((flag&m)[:n],seen,base['random'][:n]!=y),test=int((m&flag)[n:].sum())) for s,m in regions.items()}
    report['repeat']=repeated
    good=[]
    for k,regions in repeated.items():
        for s,d in regions.items():
            rows=[report[t][k][s]['all'] for t in ('random','ordered')]
            if d['test'] and all(row['fixed']>row['harmed'] for row in rows):
                good.append(dict(method=k,scope=s,first_two=rows,repeat=d))
    report['positive_both']=good
    report['method']='Compare two estimates of age-stage effects from disjoint within-fold calibration orders: a label-logit offset and a class-conditional age/service-pattern distribution. The underlying data-driven boundaries and outer passengers are shared. Paired results are reported for the whole population, visible-charge groups, children, and the pre-existing six-model blind region.'
    print(good,flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/reconcile_age_stage_evidence_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
