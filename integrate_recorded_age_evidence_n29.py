"""Compare observed-age outcome odds with exact marginalization over age for every manifest row."""
import json

import numpy as np
from scipy.special import logit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count, tree
from cabin_basket_champion_n29 import data
from marginalize_missing_registration_n29 import fields, FIELDS


def score(x,age,y,t,q):
    seen=t[np.isfinite(age[t])]
    prior=tree().fit(x[t],y[t]).predict_proba(x[q])[:,1]
    complete_prior=tree().fit(x[seen],y[seen]).predict_proba(x[q])[:,1]
    predictions=[]
    for bins in ([13,18,25,40,60],np.unique(np.quantile(age[seen],np.arange(1,6)/6))):
        a=np.digitize(age,bins)
        classes=np.eye(len(bins)+1)
        age_model=tree().fit(x[seen],a[seen])
        weight=age_model.predict_proba(x[q])
        states=age_model.classes_
        model=tree().fit(np.c_[x[seen],classes[a[seen]]],y[seen])
        m=[]
        for v in states:
            ask=np.c_[x[q],np.tile(classes[v],(len(q),1))]
            m.append(model.predict_proba(ask)[:,1])
        probs=np.column_stack(m)
        masked=(weight*probs).sum(1)
        # For missing age the 'recorded' view is itself integrated.
        actual=masked.copy()
        pos=np.flatnonzero(np.isfinite(age[q]))
        present=np.searchsorted(states,a[q[pos]])
        np.testing.assert_array_equal(states[present],a[q[pos]])
        actual[pos]=probs[pos,present]
        predictions.append(logit(np.c_[prior,complete_prior,masked,actual].clip(.001,.999)))
    return np.stack(predictions,axis=1)


def policies(raw,b,observed,conf):
    arr=raw*np.where(b,-1.,1.)[:,None,None]
    prior,complete,mean,actual=(arr[:,:,j] for j in range(4))
    standard=prior+actual-mean
    common=complete+actual-mean
    flip=(standard>0).all(1)
    return dict(corrected=observed&flip,new_over_actual=observed&flip&(actual<=0).all(1),
                both_priors=observed&flip&(common>0).all(1)&(actual<=0).all(1),
                reliable_increment=observed&flip&(prior-mean>conf[:,None]).all(1),
                absent=~observed&(mean>0).all(1))


def run():
    frame,y,g,ids,folds,conf,parent,masks,solo=data()
    base,_,blocks=fields(frame)
    x=np.column_stack([base,*[v for field,v in zip(FIELDS,blocks,strict=True) if field!='AgeBand']])
    age=frame.Age.to_numpy()
    n=len(y)
    cache,report={},{}
    for tag,fold in folds.items():
        raw=np.empty((len(frame),2,4))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(frame))
            assert not np.isin(g[t],frame.PassengerId.iloc[q].str[:4]).any()
            if tag=='ordered' and k==8:
                raw[q]=cache['random'][q]
            else:
                raw[q]=score(x,age,y,t,q)
        cache[tag]=raw
        b=parent[tag]
        rows={}
        for name,flag in policies(raw,b,np.isfinite(age),conf).items():
            row={s:count(flag[:n],m,b[:n]!=y) for s,m in masks[tag].items()}
            row['test']=int(flag[n:].sum())
            rows[name]=row
        diagnostics={}
        for key,scope in [('artificially_hidden',np.isfinite(age[:n])),('naturally_missing',~np.isfinite(age[:n]))]:
            direct=raw[:n,:,1].mean(1)>=0
            integrated=raw[:n,:,2].mean(1)>=0
            diagnostics[key]=dict(rows=int(scope.sum()),corrected=int((scope & (direct!=y)&(integrated==y)).sum()),
                                  harmed=int((scope&(direct==y)&(integrated!=y)).sum()))
        report[tag]=dict(policies=rows,missing_age_controls=diagnostics)
        print(tag,[(s,v['all'],v['hard'],v['test']) for s,v in rows.items()],diagnostics,flush=True)
    dst=ART/'nov29_integrate_recorded_age_evidence'
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst/'aligned.npz',ids=ids,y=y,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/integrate_recorded_age_evidence.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
