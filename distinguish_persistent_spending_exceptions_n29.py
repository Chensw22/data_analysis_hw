"""Can new predictors order each real exception ahead of a similar, correctly classified passenger?"""
import json

import numpy as np
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT
from matched_receipt_risk_sets_n29 import design
from remaining_shared_misses_after_panels_n29 import repeated_objections, restore
from tied_cabin_age_releases_n29 import data


def assignments(frame, g, b, truth, scope, service, logmax, conf):
    cases = np.flatnonzero(scope & (truth != b))
    controls = np.flatnonzero(scope & (truth == b))
    deck = frame.Cabin.str[:1]
    cats = [v.fillna('?').astype(str).to_numpy() for v in
            (frame.HomePlanet,frame.Destination,frame.CryoSleep,deck)]
    same_service = service[cases,None] == service[controls]
    same_decision = b[cases,None] == b[controls]
    diff = abs(logmax[cases,None]-logmax[controls]) + abs(conf[cases,None]-conf[controls])
    for v in cats:
        diff += (v[cases,None] != v[controls])
    size = frame.PassengerId.str[:4].map(frame.PassengerId.str[:4].value_counts()).to_numpy()
    diff += .5 * abs(np.log(size[cases,None])-np.log(size[controls]))
    diff[(g[cases,None]==g[controls]) | ~same_service | ~same_decision] = np.inf
    left, right = linear_sum_assignment(diff)
    assert len(left)==len(cases) and np.isfinite(diff[left,right]).all()
    a,b = cases[left],controls[right]
    return a,b,dict(exact_origin=int((cats[0][a]==cats[0][b]).sum()),
                    exact_sleep=int((cats[2][a]==cats[2][b]).sum()),exact_deck=int((cats[3][a]==cats[3][b]).sum()),
                    median_absolute_pilot_margin_gap=float(np.median(abs(conf[a]-conf[b]))),
                    median_absolute_log_charge_gap=float(np.median(abs(logmax[a]-logmax[b]))))


def summarize(scores, a, b):
    gap = scores[a]-scores[b]
    return dict(correct_order=int((gap>0).sum()), reverse=int((gap<0).sum()), tied=int((gap==0).sum()),
                paired_accuracy=float((np.sign(gap).mean()+1)/2))


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same = data()
    n=len(y)
    core,repeated=repeated_objections(f,y,ids,folds,conf,base,masks,solo,same)
    quiet=core & ~repeated.any(1)
    _,service,dom,logmax,_=design(f)
    d=base['random'][:n]
    panels={}
    for label,which,expected in [('zero', (dom[:n]==0)&d,301),('personal',(dom[:n]==2)&~d,209)]:
        a,b,quality=assignments(f,g,d,y,quiet&which,service,logmax,conf)
        assert len(a)==expected
        panels[label]=(a,b,quality)
    report=dict(method='Match each persistent error to one distinct correctly classified passenger whose incumbent decision and largest service match exactly. Minimize global distance in origin, destination, sleep, deck, booking size, maximum charge and original confidence. No match within a booking; all pairs are descriptive and cannot be constructed without labels. Random and ordered use exactly the same pairs. Repeated passengers from the same booking may appear across pairs.', results={})
    signed={}
    for tag,fold in folds.items():
        raw=restore('matched_receipt_risk_sets',tag,fold,ids,'score',dom!=1).mean(1)
        group=restore('correlated_spending_exceptions',tag,fold,ids,'scores')
        sign=np.where(d,-1.,1.)
        toward_error=raw*np.where(d^(dom[:n]==0),-1.,1.)[:,None]
        signed[tag]=dict(parent_confidence=-conf[:n],matching_prior=toward_error[:,0],
                         matched_conditional=toward_error[:,1],conditional_increment=toward_error[:,1]-toward_error[:,0],
                         ordinary_tree=toward_error[:,2],order_exception=group[:,-1]*sign)
    for label,(a,b,quality) in panels.items():
        report['results'][label]=dict(pairs=len(a),matching=quality,scores={})
        for tag,scores in signed.items():
            result={k:summarize(v,a,b) for k,v in scores.items()}
            report['results'][label]['scores'][tag]=result
            print(label,tag,[(k,round(v['paired_accuracy'],3)) for k,v in result.items()],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/distinguish_persistent_spending_exceptions.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
