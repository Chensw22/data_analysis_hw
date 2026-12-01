"""Test conditional sign reversals as an error-risk marker beyond ordinary confidence."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from contextual_outcome_reversals_d01 import OUT as SIGNAL
from five_scored_releases_d01 import load
from overlap_manifest_error_repairs_d01 import OUT as OVERLAP

OUT = ART/'dec01_calibrate_contextual_reversals'
REPORT = ROOT/'reports/nov23_matched_learning_curve/calibrate_contextual_reversals_d01.json'


def shifted(z, direction, kind, margin, base_risk, random):
    # Shuffle across nearby baseline-risk records within fixed decision and spending strata.
    fake = z.copy()
    for k in np.unique(kind+4*direction):
        idx = np.flatnonzero(kind+4*direction == k)
        order = np.lexsort((random.random(len(idx)),base_risk[idx],np.digitize(margin[idx],[.5,1,2,4])))
        for rows in np.array_split(idx[order],max(1,len(order)//10)):
            if len(rows)>1:
                delta = random.integers(1,len(rows))
                fake[rows] = z[np.roll(rows,delta)]
    return fake


def odds(x,t,h,y):
    scale = StandardScaler().fit(x[t])
    model = LogisticRegression(C=.12, max_iter=500).fit(scale.transform(x[t]).clip(-6,6),y[t])
    return model.predict_proba(scale.transform(x[h]).clip(-6,6))[:,1]


def run():
    ids,y,parent,known,later,_,_ = load()
    n = len(y)
    with np.load(OVERLAP/'aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        unresolved = a['uncovered']
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        margin = a['conf']
    f = pd.concat([pd.read_csv(ROOT/'data/raw'/z) for z in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(f.PassengerId,ids)
    group = f.PassengerId.str[:4].to_numpy()
    charge = f[FEES].gt(0).to_numpy()
    kind = charge[:,[1,2]].any(1).astype(int)+2*charge[:,[0,3,4]].any(1)
    direction = np.where(parent,-1,1)
    wrong = y!=parent[:n]
    early = np.r_[known & ~later, np.zeros(len(ids)-n,bool)]
    scopes = dict(all=np.ones(len(ids),bool),unresolved=unresolved,
                  zero_positive=unresolved&(kind==0)&parent,mixed_negative=unresolved&(kind==3)&~parent)
    def assess(v):
        return {s:dict(all=count(v[:n]&m[:n],known,wrong),later=count(v[:n]&m[:n],later,wrong),
                       test=int((v[n:]&m[n:]).sum())) for s,m in scopes.items()}
    plans = []
    probabilities = []
    OUT.mkdir(exist_ok=True)
    for tag in ('d01-reversal-7817','d01-reversal-6521','contiguous'):
        with np.load(SIGNAL/f'{tag}.npz') as a:
            np.testing.assert_array_equal(a['ids'],ids)
            np.testing.assert_array_equal(a['y'],y)
            fold,receipt,location = [a[k] for k in ('folds','receipt','location')]
        calfold = allocation(group,tag+'-calfreeze',3)
        personal,restricted,raw,collapsed,lo,hi = receipt.T
        delta = (hi-lo).clip(-1,1)
        loc = (location[:,5]-location[:,4]).clip(-1,1)
        restricted_risk = direction*logit(restricted.clip(.002,.998))
        baseline = np.c_[parent,margin,np.log1p(margin),np.eye(4)[kind],
                         restricted_risk,direction*logit(location[:,1].clip(.002,.998)),
                         direction*logit(personal.clip(.002,.998)),direction*logit(location[:,0].clip(.002,.998))]
        strength = np.column_stack([delta,np.maximum(-delta,0),delta<0,loc,
                                    direction*(raw-collapsed),direction*(raw-restricted)])
        cov = lambda z: np.c_[baseline,z,z*np.minimum(margin[:,None],4),z*restricted_risk[:,None]]
        risk = np.full((len(ids),3),np.nan)
        for k in range(5):
            for j in range(3):
                t = np.flatnonzero((fold==k)&(calfold!=j)&early)
                q = np.flatnonzero((fold==k)&(calfold==j))
                assert t.max()<n and not np.isin(group[t],group[q]).any()
                # All signals on the calibration and target orders come from exactly the same base fit.
                fake = np.zeros_like(strength)
                for partition,rows in enumerate((t,q)):
                    fake[rows]=shifted(strength[rows],parent[rows],kind[rows],margin[rows],restricted_risk[rows],
                        np.random.default_rng(54571+k*10+j*2+partition))
                for col,x in enumerate((baseline,cov(strength),cov(fake))):
                    risk[q,col] = odds(x,t,q,wrong)
        assert np.isfinite(risk).all()
        flags = risk>.5
        changes = dict(ordinary=flags[:,0],real=flags[:,1],sham=flags[:,2],
                       only_real=flags[:,1]&~flags[:,0]&~flags[:,2],
                       inverted_real=flags[:,1]&(delta<0))
        probabilities.append(risk)
        plans.append(changes)
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,risk=risk,delta=delta)
    repeated = {k:np.stack([p[k] for p in plans]).sum(0)>=2 for k in plans[0]}
    avg = np.mean(probabilities,axis=0)
    quality = {}
    for name,area in scopes.items():
        quality[name] = {}
        for tag,mask in dict(known=known,later=later).items():
            use = area[:n]&mask
            quality[name][tag] = [dict(logloss=log_loss(wrong[use],s[use]),brier=brier_score_loss(wrong[use],s[use]),
                                         auc=roc_auc_score(wrong[use],s[use])) for s in avg[:n].T]
    result = dict(repeated={k:assess(v) for k,v in repeated.items()},quality=quality,
                  columns=['confidence_and_monotone_scores','plus_real_reversal','plus_mismatched_reversal'],
                  method='Fit error calibration on earlier labelled passengers in other orders of the same held-out '
                    'outer fold. Compare confidence and monotone state probabilities against added sign and size of '
                    'unrestricted state effects, including interactions with baseline risk. For a negative control '
                    'rotate the added diagnostics within parent predictions, spending type, and groups of similar '
                    'confidence and ordinary predicted risk. Do not use later labels to fit either error calibrator; '
                    'base outcome models train on all other outer orders, and historical cohort definition reused labels.')
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,parent=parent,scores=np.stack(probabilities),**repeated)
    print(result['repeated']['only_real'],quality['unresolved'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
