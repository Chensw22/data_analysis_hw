"""Identify solo consensus errors using disjoint-order matched cases and calibrated absolute risks."""
import json

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from complementary_error_coverage_n29 import load, votes
from coupled_service_champion_n29 import data
from paired_view_interactions_n28 import matrices


def fields(frame):
    reg, receipt, berth, _ = matrices(frame)
    return [reg, np.c_[reg, berth], np.c_[reg, berth, receipt]]


def risk(p, views, y, t, q, solo, seed):
    # Every training prediction excluded the focal outer fold AND its own inner fold.
    decision = (p >= .5).all(1)
    agree = ((p >= .5) == decision[:,None]).all(1)
    strength = np.where(decision[:,None],p,1-p)
    t = t[solo[t] & agree[t]]
    wrong = (decision[t] != y[t]).astype(int)
    edges = np.quantile(strength[t].mean(1), np.arange(1,8)/8)
    bucket = decision.astype(int)*8 + np.digitize(strength.mean(1), edges)
    calibration = np.c_[strength, strength.mean(1)**2, decision, strength*decision[:,None]]
    scaler = StandardScaler().fit(calibration[t])
    base = LogisticRegression(C=.15).fit(scaler.transform(calibration[t]),wrong)
    base_logit = base.decision_function(scaler.transform(calibration))
    scores = [base_logit[q]]
    for view in views:
        combined = np.c_[view, view*decision[:,None]]
        norm = StandardScaler().fit(combined[t])
        x = norm.transform(combined).clip(-5,5)
        rng = np.random.default_rng(seed)
        a,b=[],[]
        for k in np.unique(bucket[t]):
            yes=t[(bucket[t]==k)&(wrong==1)]
            no=t[(bucket[t]==k)&(wrong==0)]
            if len(no) and len(yes):
                a.extend(np.repeat(yes,6))
                b.extend(rng.choice(no,6*len(yes)))
        delta=x[a]-x[b]
        pair=LogisticRegression(C=.015,fit_intercept=False).fit(np.r_[delta,-delta],np.r_[np.ones(len(delta)),np.zeros(len(delta))])
        u=x@pair.coef_[0]
        adjusted=base_logit+u
        # Preserve each score bin's aggregate estimated risk, allowing within-bin reordering.
        for k in np.unique(bucket[t]):
            m=t[bucket[t]==k]
            lo,hi=-15.,15.
            for _ in range(40):
                shift=(lo+hi)/2
                if expit(adjusted[m]+shift).mean() < expit(base_logit[m]).mean():
                    lo=shift
                else:
                    hi=shift
            adjusted[bucket==k]+=(lo+hi)/2
        scores.append(adjusted[q])
    return np.column_stack(scores),decision[q],agree[q]


def run():
    f,y,g,ids,folds,conf,parent,masks,solo=data()
    n=len(y)
    views=fields(f)
    bags={tag:load('paired_training_perturbations',tag,ids,y) for tag in folds}
    cores={tag:masks[tag]['hard'] & ~votes(tag,ids,y,parent[tag])[:n].any(1) &
           ((bags[tag][:n]>=.5)==parent[tag][:n,None,None]).all((1,2)) for tag in folds}
    shared_solo=cores['random'] & cores['ordered'] & (parent['random'][:n]==parent['ordered'][:n]) & solo[:n]
    assert (shared_solo & (parent['random'][:n]!=y)).sum()==277
    report,cache={},{}
    for tag,fold in folds.items():
        other='ordered' if tag=='random' else 'random'
        score=np.zeros((len(f),4))
        enabled=np.zeros(len(f))
        for k in range(8):
            t=np.flatnonzero(fold!=k)
            h=np.flatnonzero(fold==k)
            test=np.arange(n,len(f))
            q=np.r_[h,test]
            assert not np.isin(g[t],f.PassengerId.iloc[q].str[:4]).any()
            v,d,a=risk(bags[other][:,k,:],views,y,t,q,solo,28920+k)
            score[h]=v[:len(h)]
            score[test]+=v[len(h):]/8
            allow=a & (d==parent[tag][q]) & solo[q]
            enabled[h]=allow[:len(h)]
            enabled[test]+=allow[len(h):]/8
        accepted=enabled>=.5
        b=parent[tag]
        wrong=b[:n]!=y
        pop=dict(masks[tag],recurring_solo=shared_solo)
        rows={}
        for j,name in enumerate(['confidence','registration','with_cabin','with_receipts']):
            flag=accepted & (score[:,j]>0)
            row={s:count(flag[:n],m,wrong) for s,m in pop.items()}
            ranks=[]
            for k in range(8):
                h=np.flatnonzero(shared_solo & (fold==k))
                ranks.extend(h[np.argsort(-score[h,j],kind='stable')[:round(len(h)*.1)]])
            row['risk_decile']={'examined':len(ranks),'errors':int(wrong[ranks].sum()),
                                'auc':float(roc_auc_score(wrong[shared_solo],score[:n,j][shared_solo]))}
            row['test']=int(flag[n:].sum())
            rows[name]=row
        cache[tag]=score
        report[tag]=rows
        print(tag,[(k,v['all'],v['recurring_solo'],v['risk_decile']) for k,v in rows.items()],flush=True)
    dst=ART/'nov29_nested_solo_error_pairs'
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst/'aligned.npz',ids=ids,y=y,shared_solo=shared_solo,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/nested_solo_error_pairs.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
