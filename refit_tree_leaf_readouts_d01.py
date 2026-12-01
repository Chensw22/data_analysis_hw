"""Learn additive tree-leaf effects from orders excluded when the trees were grown."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT=ART/'dec01_refit_tree_leaf_readouts'
REPORT=ROOT/'reports/nov23_matched_learning_curve/refit_tree_leaf_readouts_d01.json'
TAGS=('leaf-readout-47213','leaf-readout-57047','contiguous')
ARMS=('native','scale','boosted_leaves','randomized_leaves','joint','context_interactions')


def estimate(x, offset, y, count_fit):
    use=x[:count_fit]
    target=y.astype(float)
    prior=offset[:count_fit]
    penalty=np.r_[2.,5.,np.full(x.shape[1]-2,12.)]
    def objective(coef):
        score=prior+use@coef
        val=np.logaddexp(0,score)-target*score
        grad=use.T@(expit(score)-target)
        return val.sum()+np.dot(penalty,coef*coef),grad+2*penalty*coef
    result=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',
                    options={'maxiter':220,'ftol':1.e-9})
    if not result.success:
        raise RuntimeError(result.message)
    return offset[count_fit:]+x[count_fit:]@result.x


def leaf_features(train_leaves, ask_leaves):
    encoder=OneHotEncoder(handle_unknown='ignore',dtype=float,sparse_output=True)
    encoder.fit(train_leaves)
    return encoder.transform(ask_leaves)


def fit_fold(features, context, group, y, train, query, blocks, seed):
    scores=[]
    assert not np.isin(group[train],group[query]).any()
    for j in range(3):
        grow=train[blocks[train]!=j]
        calibrate=train[blocks[train]==j]
        ask=np.r_[calibrate,query]
        assert not np.isin(group[grow],group[ask]).any()
        booster=boost().fit(features[grow],y[grow])
        extra=ExtraTreesClassifier(n_estimators=48,max_depth=5,min_samples_leaf=30,max_features=.65,
                                    n_jobs=1,random_state=seed).fit(features[grow],y[grow])
        w=len(calibrate)
        raw=booster.predict(features[ask],raw_score=True)
        lgb_leaves=booster.booster_.predict(features[ask],pred_leaf=True)
        extra_leaves=extra.apply(features[ask])
        first=leaf_features(lgb_leaves[:w],lgb_leaves)
        second=leaf_features(extra_leaves[:w],extra_leaves)
        scale=csr_matrix(np.c_[np.ones(len(ask)),raw/4])
        pooled=hstack([scale,first,second],format='csr')
        # Interactions share the global leaf coefficients and therefore
        # shrink toward the pooled result where a billing profile is rare.
        expand=hstack([pooled,*[first.multiply(.65*(context[ask]==c)[:,None]) for c in range(4)]],format='csr')
        views=(scale,hstack([scale,first],format='csr'),hstack([scale,second],format='csr'),pooled,expand)
        out=np.column_stack([raw[w:],*[estimate(v,raw,y[calibrate],w) for v in views]])
        scores.append(out)
    return np.mean(scores,axis=0)


def run():
    ids,y,base,known,later,shared,persistent,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    group=frame.PassengerId.str[:4].astype(int).to_numpy()
    amounts=frame[FEES].gt(0).to_numpy()
    retail=amounts[:,[1,2]].any(1).astype(int)
    personal=amounts[:,[0,3,4]].any(1).astype(int)
    basin=retail+2*personal
    x=np.column_stack(matrices(frame))
    early=~np.isin(group[:n],np.unique(group[:n][later]))
    wrong=base[:n]!=y
    scopes=dict(all=known,common=known&shared[:n],persistent=known&persistent[:n],late=later,
                zero=known&(basin[:n]==0),mixed=known&(basin[:n]==3))
    def stats(flag):
        return {name:count(flag[:n],m,wrong) for name,m in scopes.items()}|{'test':int(flag[n:].sum())}
    results={}
    masks=[]
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        fold=group*4//(group.max()+1) if tag=='contiguous' else allocation(group,tag,4)
        inner=allocation(group,tag+'grow',3)
        scores=np.full((len(ids),len(ARMS)),np.nan)
        for k in range(4):
            train=np.flatnonzero(early&(fold[:n]!=k))
            q=np.flatnonzero(fold==k)
            scores[q]=fit_fold(x,basin,group,y,train,q,inner,27911+k)
        assert np.isfinite(scores).all()
        decisions=scores>=0
        native,scale,boosted,randomized,joint,split=(decisions!=base[:,None]).T
        new_core=joint&~native&~scale
        rules=dict(joint=joint, new_joint=new_core, shared_new=new_core&boosted&randomized,
                   context_only=split&~joint&~native&~scale,
                   joint_context_confirmed=new_core&split)
        masks.append(rules)
        results[tag]=dict(correct=dict(zip(ARMS,(decisions[:n][known]==y[known,None]).sum(0).tolist(),strict=True)),
                          actions={key:stats(mask) for key,mask in rules.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=scores,fold=fold,**rules)
    repeats={name:np.stack([m[name] for m in masks]).sum(0)>=2 for name in masks[0]}
    results['repeated']={name:stats(mask) for name,mask in repeats.items()}
    np.savez_compressed(OUT/'actions.npz',ids=ids,y=y,parent=base,**repeats)
    REPORT.write_text(json.dumps(dict(reference=59199611, arms=ARMS,results=results,method=
        'Hold out entire bookings. For each outer split rotate through three inner groups, grow supervised '
        'LightGBM and ExtraTrees bases on two groups and re-estimate terminal-leaf effects using only the '
        'third group. Compare intercept and scale, each leaf basis alone, both, and extra within-billing '
        'effects. The training rows for the leaves and the effects are disjoint. Reserved later orders are '
        'omitted from both steps. Historical reference decisions are used only in evaluation.'
    ),indent=2)+'\n')
    print(results['repeated'])


if __name__=='__main__':
    with threadpool_limits(1):
        run()
