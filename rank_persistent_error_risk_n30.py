"""Audit absolute error rates by risk rank and validate threshold selection on disjoint bookings."""
import json

import numpy as np
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from joint_booking_interactions_n30 import OUT as BOOKING
from three_tied_releases_n30 import data


def counts(flag, wrong, groups):
    return dict(fixed=int((flag & wrong).sum()), harmed=int((flag & ~wrong).sum()),
                orders=int(np.unique(groups[flag]).size))


def estimate(x, y, t, q):
    # A fixed set of nested upper tails. Select on calibration orders alone.
    # The empty rule is available when keeping all original predictions is preferable.
    grid = np.quantile(x[t], [.8,.9,.95,.98,.99])
    net = np.array([np.sum(2*y[t][x[t]>=cut].astype(int)-1) for cut in grid])
    idx = int(np.argmax(net))
    return (x[q]>=grid[idx]) if net[idx]>0 else np.zeros(len(q),bool)


def run():
    f,y,g,ids,folds,_,base,masks,_,same=data()
    n=len(y)
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        blind=z['blind']
    rows = {}
    for tag,fold in folds.items():
        with np.load(ART/'nov30_subthreshold_receipt_and_booking_risk'/(tag+'.npz')) as z:
            for k,v in [('ids',ids),('fold',fold),('y',y)]:np.testing.assert_array_equal(z[k],v)
            risks=expit(z['risks'])
        selected=blind[:n]&masks[tag]['all']
        assert np.isfinite(risks[:n][selected]).all()
        wrong=base[tag][:n]!=y
        table={};cal={}
        for j,model in enumerate(('confidence','direct','augmented')):
            x=risks[:,j]
            table[model]={}
            predicted=np.zeros(n,bool)
            test=[]; predicted_rank=np.zeros(n,bool)
            for c in (False,True):
                ix=np.flatnonzero(selected & (base[tag][:n]==c))
                if j==0:print(tag,'class',int(c),'errors',int(wrong[ix].sum()),'of',len(ix),flush=True)
                cut=np.quantile(x[ix],[.8,.9,.95,.98,.99])
                tails={}
                for pct,value in zip((20,10,5,2,1),cut):
                    pick=x[ix]>=value
                    tails[str(pct)]=dict(**counts(pick,wrong[ix],g[ix]),mean_risk=float(x[ix][pick].mean()))
                table[model][str(c)]=tails
                test_q=n+np.flatnonzero(blind[n:] & (base[tag][n:]==c))
                ballots=[]
                # This is a secondary diagnostic on already cross-fitted scores. Within each
                # original fold the gate scores for different inner folds may have used each
                # other's labels; recalibrating on separate outer bookings is not a fresh holdout.
                for train,val in GroupKFold(4,shuffle=True,random_state=30187).split(ix,groups=g[ix]):
                    t,q=ix[train],ix[val]
                    predicted[q]=estimate(x,wrong,t,q)
                    predicted_rank[q]=x[q]>=np.quantile(x[t],.95)
                    ballots.append(estimate(x,wrong,t,test_q))
                test.extend(test_q[np.sum(ballots,axis=0)>=3])
            cal[model]=dict(learned=counts(predicted,wrong,g),top_five_percent=counts(predicted_rank,wrong,g),
                            test_voted_by_at_least_three=int(len(test)))
        rows[tag]=dict(tails=table,threshold_checks=cal)
        print(tag,cal,flush=True)
    report=dict(results=rows,scope='6,281 previously unchallenged passengers containing 659 known errors. '
        'Compute ranking separately for the two original decisions, compare top 1/2/5/10/20 percent, and '
        'estimate a profitable tail on a separate booking split. Fold-level and calibration labels have been reused '
        'in historical development; this diagnostic cannot serve as an independent validation of a selected tail.')
    (ROOT/'reports/nov23_matched_learning_curve/rank_persistent_error_risk_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
