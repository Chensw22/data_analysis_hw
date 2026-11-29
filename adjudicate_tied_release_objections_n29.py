"""Cross-calibrate new receipt, registration, and shared-failure predictions within held order folds."""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from complementary_error_coverage_n29 import load
from tied_cabin_age_releases_n29 import data


def evidence(tag,b,ids,y,conf,paid,solo):
    sign=np.where(b,-1.,1.)[:,None]
    independent,joint,sham,stack=(load('shared_view_failure_state',tag,ids,y).mean(1)*sign).T
    additive,residual=(load('local_residual_basket_effects',tag,ids,y).mean(1)*sign).T
    fine=load('calibrated_cabin_receipt_tables',tag,ids,y).mean(1)[:,1,:]*sign
    pooled=load('pooled_cabin_service_associations',tag,ids,y).mean((1,2))*sign
    direct,observed_prior,masked,age=(load('integrate_recorded_age_evidence',tag,ids,y).mean(1)*sign).T
    scores=np.c_[joint,residual,fine[:,0],pooled[:,0],age+direct-masked].clip(-12,12)
    controls=np.c_[independent,additive,fine[:,0]-fine[:,1],pooled[:,0]-pooled[:,1],age].clip(-12,12)
    shift=(scores-controls).clip(-6,6)
    # The two cabin/receipt estimators share a vote.
    votes=np.c_[scores[:,0]>0,scores[:,1]>0,(scores[:,2:4]>0).all(1),scores[:,4]>0]
    base=np.c_[conf.clip(max=5.),b,paid,solo,stack,independent,additive,age]
    return votes,[base,np.c_[base,controls],np.c_[base,controls,shift,votes]]


def run():
    f,y,g,ids,folds,conf,parent,masks,solo,agreed=data()
    n=len(y)
    paid=f[FEES].gt(0).any(axis=1).to_numpy()
    with np.load(ART/'nov29_nested_solo_error_pairs/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        core=z['shared_solo']
    cache,report={},{}
    for tag,fold in folds.items():
        b=parent[tag]
        wrong=b[:n]!=y
        votes,design=evidence(tag,b,ids,y,conf,paid,solo)
        score=np.zeros((len(f),3))
        for k in range(8):
            h=np.flatnonzero(fold==k)
            orders=np.unique(g[h])
            if tag=='random':
                orders=np.random.default_rng(29751+k).permutation(orders)
            for part in np.array_split(orders,4):
                held=np.isin(g[h],part)
                t=h[~held&masks[tag]['all'][h]&agreed[tag][h]]
                q=h[held]
                assert not np.isin(g[t],g[q]).any()
                for j,x in enumerate(design):
                    scaler=StandardScaler().fit(x[t])
                    model=LogisticRegression(C=.035,max_iter=250).fit(scaler.transform(x[t]),wrong[t])
                    score[q,j]=model.decision_function(scaler.transform(x[q]))
                    score[n:,j]+=model.decision_function(scaler.transform(x[n:]))/32
        cache[tag]=score
        basic,control,full=score.T
        rules=dict(any=votes.any(1),majority=votes.sum(1)>=3,all_sources=votes.all(1),
                   plain=basic>0,calibrated=full>0,added_by_new=(full>0)&(control<=0),
                   two_sources=(full>0)&(votes.sum(1)>=2))
        rows={}
        for name,flag in rules.items():
            flag=flag&agreed[tag]
            row={s:count(flag[:n],m,wrong) for s,m in dict(masks[tag],historical_solo=core).items()}
            row['test']=int(flag[n:].sum())
            rows[name]=row
        report[tag]=dict(agreement_train=int(agreed[tag][:n].sum()),agreement_test=int(agreed[tag][n:].sum()),rules=rows)
        print(tag,[(s,v['all'],v['hard'],v['historical_solo'],v['test']) for s,v in rows.items()],flush=True)
    dst=ART/'nov29_adjudicate_tied_release_objections'
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst/'aligned.npz',ids=ids,y=y,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/adjudicate_tied_release_objections.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
