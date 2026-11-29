"""Cross-fit a common-error adjudicator across differently modeled forms of spending dependence."""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from coupled_service_champion_n29 import data
from conditional_challenger_confidence_n29 import load_scores
from tilted_learning_paths_n29 import split_test


def evidence(tag,ids,y,solo):
    sources=['registry_charge_state_dependence','all_service_partition_dependence',
             'graded_spending_family_dependence','passenger_companion_charge_dependence']
    registry,partitions,amounts,peer=[load_scores(s,tag,ids,y) for s in sources]
    full=np.c_[registry[:,:,0],partitions[:,:5,0].mean(1),partitions[:,5:,0].mean(1),amounts[:,:,0].mean(1),peer[:,:,2]]
    extra=np.c_[registry[:,:,1],partitions[:,:5,1].mean(1),partitions[:,5:,1].mean(1),amounts[:,:,1].mean(1),peer[:,:,2]-peer[:,:,1]]
    assert not np.any(full[solo,-4:]) and not np.any(extra[solo,-4:])
    return full,extra


def run():
    frame,y,g,ids,folds,conf,base,masks,solo=data()
    n=len(y)
    groups=frame.PassengerId.str[:4].to_numpy()
    paid=frame[FEES].gt(0).any(axis=1).to_numpy()
    result,cache={},{}
    for tag,fold in folds.items():
        b=base[tag]
        full,extra=evidence(tag,ids,y,solo)
        sign=np.where(b,-1.,1.)[:,None]
        opinion=(full*sign).clip(-10,10)
        delta=(extra*sign).clip(-6,6)
        voices=(opinion>0)&(delta>0)
        # Multiple correlated estimates from one family share one vote.
        sources=np.c_[voices[:,:3].any(1),voices[:,3:5].all(1),voices[:,5],voices[:,6:].any(1)]
        baseline=np.c_[conf,conf.clip(max=1.),b,paid,solo,conf*b,conf*paid]
        simple=np.c_[baseline,opinion-delta]
        augmented=np.c_[simple,delta,delta*b[:,None],delta*paid[:,None],sources]
        designs=[baseline,simple,augmented]
        wrong=b[:n]!=y
        tf=split_test(groups[n:],tag,g,fold)
        score=np.full((len(frame),3),np.nan)
        for k in range(8):
            hold=np.flatnonzero(fold==k)
            test=n+np.flatnonzero(tf==k)
            orders=np.unique(g[hold])
            if tag=='random':
                orders=np.random.default_rng(29834+k).permutation(orders)
            blocks=np.array_split(orders,4)
            assignment=np.searchsorted([max(v) for v in blocks[:-1]],groups[test]) if tag=='ordered' else np.array([int(v)%4 for v in groups[test]])
            for j,block in enumerate(blocks):
                kept=np.isin(g[hold],block)
                t=hold[(~kept)&masks[tag]['all'][hold]]
                q=np.r_[hold[kept],test[assignment==j]]
                assert not np.isin(g[t],groups[q]).any()
                for i,matrix in enumerate(designs):
                    scaler=StandardScaler().fit(matrix[t])
                    model=LogisticRegression(C=.05,solver='newton-cholesky').fit(scaler.transform(matrix[t]),wrong[t])
                    score[q,i]=model.decision_function(scaler.transform(matrix[q]))
        assert np.isfinite(score).all()
        context,ind,inter=score.T
        rules=dict(any_source=sources.any(1),two_sources=sources.sum(1)>=2,
                   calibrated=inter>0,new_joint_evidence=(ind<=0)&(inter>0)&sources.any(1),
                   confirmed=(context<=0)&(inter>0)&(sources.sum(1)>=2))
        r={}
        for label,fl in rules.items():
            r[label]={s:count(fl[:n],p,wrong) for s,p in masks[tag].items()}
            r[label]['test']=int(fl[n:].sum())
        cache[tag]=score
        result[tag]=r
        print(tag,[(k,v['all'],v['hard']) for k,v in r.items()],flush=True)
    out=ART/'nov29_combine_charge_dependence_views'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'aligned.npz',ids=ids,y=y,**cache)
    (ROOT/'reports/nov23_matched_learning_curve/combine_charge_dependence_views.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
