"""Assess whether intervention-induced probability changes predict errors before any classifier changes sides."""
import json

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from budget_matched_receipt_replacements_n30 import DONORS
from joint_booking_interactions_n30 import OUT as BOOKING
from map_broad_rescue_overlap_n30 import restore
from three_tied_releases_n30 import data


def designs(receipt, suppressed, booking, base, conf, solo, paid, personal):
    side = np.where(base, -1., 1.)[:,None]
    ra, loose, exact = (receipt[:,[0,1,5]]*side).T
    ordinary, tail, fixed, adaptive, placebo = (suppressed[:,:5]*side).T
    single, individual, constant, joint = (booking*side).T
    valid = (receipt[:,8]>=DONORS)
    # Expose a fixed, low-dimensional set of continuous log-odds changes. A source
    # with unavailable evidence contributes zero; availability is explicitly encoded.
    deltas = np.c_[(ra-loose)*paid, (ra-exact)*valid, (adaptive-fixed)*paid, (adaptive-placebo)*paid,
                    (tail-ordinary)*paid, (joint-individual)*~solo, (joint-constant)*~solo].clip(-5,5)
    direct = np.c_[ra*paid,ordinary*paid, single].clip(-6,6)
    context = np.c_[base, np.minimum(conf,5), base*np.minimum(conf,5), paid, personal, solo, valid]
    reference = np.c_[context, direct]
    augmented = np.c_[reference, deltas, deltas*side]
    # These classifiers may all still predict the original decision. Report on this
    # population separately to distinguish softer evidence from direct objections.
    none = (~paid | ((ra<=0)&(tail<=0)&(adaptive<=0))) & (solo | (joint<=0))
    return (context, reference, augmented), none


def score(x, train, target, query):
    center=x[train].mean(0)
    scale=x[train].std(0).clip(.4)
    model=LogisticRegression(C=.12,max_iter=500).fit((x[train]-center)/scale,target[train])
    return model.decision_function((x[query]-center)/scale)


def run():
    frame,y,g,ids,folds,conf,base,masks,solo,same=data()
    n=len(y)
    fees=frame[FEES].fillna(0).to_numpy()
    paid=fees.max(1)>0
    personal=paid & np.isin(fees.argmax(1),[0,3,4])
    out=ART/'nov30_subthreshold_receipt_and_booking_risk'
    out.mkdir(exist_ok=True)
    report={}
    with np.load(BOOKING/'aligned.npz') as bank:
        for key,v in [('ids',ids),('y',y),('fold',folds['random']),('ordered_fold',folds['ordered'])]:
            np.testing.assert_array_equal(bank[key],v)
        blind=bank['blind']
        for mode,fold in folds.items():
            z=[restore('nov30_'+folder,mode,fold,ids,y,paid) for folder in
                ('budget_matched_receipt_replacements','suppress_misleading_dominant_charge')]
            parent=base[mode];wrong=parent[:n]!=y
            views,none=designs(*z,bank[mode],parent,conf,solo,paid,personal)
            prob=np.full((len(ids),3),np.nan);test_scores=[]
            for k in range(8):
                valid=np.flatnonzero((fold==k)&masks[mode]['all']&same[mode][:n])
                outer_test=np.arange(n,len(ids))
                # Everything used to calibrate a local held passenger shares their
                # excluded outer fold. No training score here is fitted on that booking.
                cv=GroupKFold(4,shuffle=True,random_state=30289)
                for a,b in cv.split(valid,groups=g[valid]):
                    t,h=valid[a],valid[b]
                    assert not np.isin(g[t],g[h]).any()
                    prob[h]=np.column_stack([score(x,t,wrong,h) for x in views])
                test_scores.append(np.column_stack([score(x,valid,wrong,outer_test) for x in views]))
            prob[n:]=np.mean(test_scores,axis=0)
            valid=np.r_[masks[mode]['all'],np.ones(len(ids)-n,bool)]&same[mode]
            assert np.isfinite(prob[valid]).all()
            c,d,a=prob.T
            sets={'direct':d>0,'augmented':a>0,'new_over_direct':(a>0)&(d<=0),
                  'added_to_both':(a>0)&(d<=0)&(c<=0),'soft_signal':(a>0)&(d<=0)&none}
            rows={}
            for name,choice in sets.items():
                flag=valid&choice
                row={k:count(flag[:n],m,wrong) for k,m in dict(all=masks[mode]['all'],new_orders=masks[mode]['new_orders'],
                    six_unreached=blind[:n],no_individual_objection=none[:n],unreached_solo=blind[:n]&solo[:n]).items()}
                row.update(test=int(flag[n:].sum()),six_unreached_test=int((flag&blind)[n:].sum()))
                rows[name]=row
            metrics={}
            for key,mask in [('all',valid[:n]),('six_unreached',valid[:n]&blind[:n])]:
                estimates=prob[:n][mask]
                yy=wrong[mask]
                metrics[key]={'rows':int(mask.sum()),'errors':int(yy.sum()),
                    'brier':np.mean((expit(estimates)-yy[:,None])**2,axis=0).tolist(),
                    'auc':[float(roc_auc_score(yy,col)) for col in estimates.T]}
            report[mode]=dict(decisions=rows,metrics=metrics)
            np.savez_compressed(out/(mode+'.npz'),ids=ids,fold=fold,y=y,risks=prob,none=none)
            print(mode,[(k,v['all'],v['six_unreached'],v['test']) for k,v in rows.items()],metrics['six_unreached'],flush=True)
    report['method']='Within each excluded outer fold fit three logistic risks: incumbent direction and confidence with applicability, plus direct experts, plus continuous intervention changes. Evaluate on disjoint whole orders. The same full-fit test expert predictions receive an average of the eight calibrations. Metrics are in context/direct/augmented order. The six-expert blind population is fixed from the previous audit.'
    (ROOT/'reports/nov23_matched_learning_curve/subthreshold_receipt_and_booking_risk_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
