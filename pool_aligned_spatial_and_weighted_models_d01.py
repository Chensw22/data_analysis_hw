"""Compare cross-architecture support on identical held bookings with nested error calibration."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from compare_local_manifest_contexts_d01 import OUT as TRANSFORMER,TAGS
from confirm_weighted_trees_at_full_support_d01 import refit
from five_scored_releases_d01 import load
from locate_unresolved_after_pair_training_d01 import OUT as PREVIOUS
from paired_view_interactions_n28 import matrices
from route_by_observed_berth_support_d01 import OUT as GEOMETRY
from suppress_manifest_order_shortcuts_d01 import OUT as NETWORK

OUT = ART/'dec01_pool_aligned_spatial_and_weighted_models'
REPORT = ROOT/'reports/nov23_matched_learning_curve/pool_aligned_spatial_and_weighted_models_d01.json'


def run():
    ids,y,b,known,later,_,_ = load()
    n = len(y)
    with np.load(PREVIOUS/'aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        remaining = a['new']
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        conf = a['conf']
    df = pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,df.PassengerId)
    x = np.column_stack(matrices(df))
    group = df.PassengerId.str[:4].to_numpy()
    fees = df[FEES].gt(0).to_numpy()
    retail = fees[:,[1,2]].any(1)
    personal = fees[:,[0,3,4]].any(1)
    early = np.r_[known&~later,np.zeros(len(ids)-n,bool)]
    wrong = b[:n]!=y
    def stats(flag):
        return dict(all=count(flag[:n],known,wrong),later=count(flag[:n],later,wrong),
                    remaining=count(flag[:n],known&remaining[:n],wrong),test=int(flag[n:].sum()),
                    test_remaining=int((flag[n:]&remaining[n:]).sum()))
    OUT.mkdir(exist_ok=True)
    report = {}
    strategies = []
    for tag in TAGS:
        with np.load(TRANSFORMER/f'{tag}.npz') as a:
            np.testing.assert_array_equal(a['ids'],ids)
            transformer = a['p']
            fold = a['fold']
        with np.load(NETWORK/f'{tag}.npz') as a:
            np.testing.assert_array_equal(a['fold'],fold)
            np.testing.assert_array_equal(a['ids'],ids)
            neural = a['scores']
        with np.load(GEOMETRY/f'{tag}.npz') as a:
            np.testing.assert_array_equal(a['ids'],ids)
            active = a['active']
        tree = np.full((len(ids),2),np.nan)
        inner = allocation(group,tag+'pool-tree-inner',4)
        for k in range(4):
            t = np.flatnonzero(fold[:n]!=k)
            q = np.flatnonzero(fold==k)
            tree[q] = refit(x,group,y,t,q,inner)
        sign = np.where(b,-1.,1.)[:,None]
        plain = sign*np.c_[logit(transformer[:,0].clip(.001,.999)),logit(neural[:,0].clip(.001,.999)),tree[:,0]]
        candidate = sign*np.c_[logit(transformer[:,1].clip(.001,.999)),
                   logit(np.where(active,neural[:,3],neural[:,1]).clip(.001,.999)),tree[:,1]]
        delta = candidate-plain
        crosses = (candidate>0)&(plain<=0)
        majority = (candidate>0).sum(1)>=2
        grade = np.sort(candidate,axis=1)
        base = np.c_[conf.clip(0,7),np.log1p(conf),b,retail,personal,plain,plain.min(1),plain.max(1)]
        with_changes = np.c_[base,delta,grade,crosses,active,delta*active[:,None]]
        separate = np.c_[with_changes,delta*np.log1p(conf[:,None]),(candidate>0)*crosses.sum(1)[:,None],
                         grade[:,[1]]*delta,delta*(retail&personal)[:,None]]
        risks = np.full((len(ids),3),np.nan)
        cal = allocation(group,tag+'spatial-pool-review',4)
        for k in range(4):
            for j in range(4):
                t = np.flatnonzero(early&(fold==k)&(cal!=j))
                q = np.flatnonzero((fold==k)&(cal==j))
                assert not np.isin(group[t],group[q]).any()
                for col,features in enumerate((base,with_changes,separate)):
                    scaler = StandardScaler().fit(features[t])
                    model = LogisticRegression(C=.15,max_iter=450).fit(scaler.transform(features[t]).clip(-6,6),wrong[t])
                    risks[q,col] = model.predict_proba(scaler.transform(features[q]).clip(-6,6))[:,1]
        assert np.isfinite(risks).all()
        prior,changed,second = (risks>.5).T
        any_cross = crosses.any(1)
        plans = dict(two_votes=any_cross&majority,three_votes=any_cross&(candidate>0).all(1),
                     nested=any_cross&changed,corroborated=any_cross&majority&changed&second,
                     extra=any_cross&~prior&changed&second, simply_both=any_cross&changed&second)
        strategies.append(plans)
        report[tag] = {k:stats(m) for k,m in plans.items()}
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,tree=tree,plain=plain,candidate=candidate,
                            risks=risks,**plans)
        print(tag,report[tag]['corroborated'],flush=True)
    repeated = {k:stats(np.stack([s[k] for s in strategies]).sum(0)>=2) for k in strategies[0]}
    REPORT.write_text(json.dumps(dict(partitions=report,repeated=repeated,
        method='Train difficulty-weighted trees on the same outer splits as the regularized neural network '
        'and local-context TabICL. The three models have matched baseline/intervention arms. Combine only '
        'when at least one intervention crosses the champion label. Fit risk readouts on other earlier '
        'bookings within the same holdout, using the same fitted base-model predictions as their queries. '
        'The fifth release and the historical uncertainty proxy reuse previously studied labels.'),indent=2)+'\n')
    print(repeated,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
