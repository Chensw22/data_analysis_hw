"""Test whether contextual sign evidence distinguishes correct local rank objections from damage."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from contextual_outcome_reversals_d01 import OUT as REVERSALS
from five_scored_releases_d01 import load
from overlap_manifest_error_repairs_d01 import OUT as PREVIOUS
from paired_view_interactions_n28 import matrices
from rank_local_opposite_passengers_d01 import OUT as RANK, edges, fit, permute_pairs

OUT = ART/'dec01_verify_rank_objections_in_context'
REPORT = ROOT/'reports/nov23_matched_learning_curve/verify_rank_objections_in_context_d01.json'


def rank_bank(x, views, g, ids, y, fold, seed):
    scores = np.full((len(ids),3),np.nan)
    for k in range(5):
        t = np.flatnonzero(fold[:len(y)]!=k)
        q = np.flatnonzero(fold==k)
        assert not np.isin(g[t],g[q]).any()
        metric = np.column_stack([((v[t]-v[t].mean(0))/np.maximum(.15,v[t].std(0))).clip(-4,4)
                                  /np.sqrt(v.shape[1]) for v in views])
        pos,neg = edges(metric,y[t],g[t])
        shuffled = permute_pairs(pos,neg,g[t],seed+k)
        bank = lgb.Dataset(x[t],y[t].astype(float),free_raw_data=False,params=dict(feature_pre_filter=False))
        for j,(left,right) in enumerate(((pos[:0],neg[:0]),(pos,neg),(pos,shuffled))):
            scores[q,j] = fit(bank,x[q],left,right)
    return scores


def run():
    ids,y,parent,known,later,_,_ = load()
    n = len(y)
    f = pd.concat([pd.read_csv(ROOT/'data/raw'/name) for name in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(f.PassengerId,ids)
    views = matrices(f)
    x = np.column_stack(views)
    g = f.PassengerId.str[:4].to_numpy()
    with np.load(PREVIOUS/'aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        remaining = a['uncovered']
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        margin = a['conf']
    charges = f[FEES].gt(0).to_numpy()
    retail = charges[:,[1,2]].any(1)
    personal = charges[:,[0,3,4]].any(1)
    sign = np.where(parent,-1,1)
    wrong = y!=parent[:n]
    areas = dict(all=np.ones(len(ids),bool), remaining=remaining,
                 zero=remaining&~retail&~personal&parent,mixed=remaining&retail&personal&~parent)
    def stats(v):
        return {key:dict(**count(v[:n],m[:n]&known,wrong),later=count(v[:n],m[:n]&later,wrong),
                         test=int((v[n:]&m[n:]).sum())) for key,m in areas.items()}
    early = np.r_[known&~later,np.zeros(len(ids)-n,bool)]
    by_part = {}
    plans = []
    OUT.mkdir(exist_ok=True)
    for i,tag in enumerate(('d01-reversal-7817','d01-reversal-6521','contiguous')):
        with np.load(REVERSALS/f'{tag}.npz') as a:
            np.testing.assert_array_equal(a['ids'],ids)
            fold,receipt,location = [a[key] for key in ('folds','receipt','location')]
        if tag=='contiguous':
            with np.load(RANK/f'{tag}.npz') as a:
                np.testing.assert_array_equal(a['fold'],fold)
                np.testing.assert_array_equal(a['ids'],ids)
                r = a['scores']
        else:
            r = rank_bank(x,views,g,ids,y,fold,11897+17*i)
        signed = r*sign[:,None]
        dissent = signed[:,1]>0
        # Compare rank strength with a marginal confidence-only detector, and with models lacking interaction.
        basic = np.c_[margin.clip(0,7),np.log1p(margin),parent,retail,personal,signed]
        signals = np.c_[sign[:,None]*logit(receipt[:,[0,1,2]].clip(.002,.998)),
                        sign[:,None]*logit(location[:,[0,1,2]].clip(.002,.998)),
                        receipt[:,5]-receipt[:,4],location[:,5]-location[:,4]]
        joint = np.c_[basic,signals]
        intensity = np.c_[joint,signals*signed[:,1,None],signals*(signed[:,1]-signed[:,0])[:,None],
                          (receipt[:,5]<receipt[:,4])[:,None]*signed,(location[:,5]<location[:,4])[:,None]*signed]
        control = np.c_[basic,signed**2,signed*signed[:,1,None],signed*np.log1p(margin[:,None])]
        inner = allocation(g,tag+'verify-objections',3)
        risks = np.full((len(ids),4),np.nan)
        for k in range(5):
            for j in range(3):
                t = np.flatnonzero((fold==k)&(inner!=j)&early)
                q = np.flatnonzero((fold==k)&(inner==j))
                assert not np.isin(g[t],g[q]).any()
                for col,design in enumerate((basic,joint,intensity,control)):
                    scaler = StandardScaler().fit(design[t])
                    train = scaler.transform(design[t]).clip(-6,6)
                    model = LogisticRegression(C=.12,max_iter=500).fit(train,wrong[t])
                    risks[q,col] = model.predict_proba(scaler.transform(design[q]).clip(-6,6))[:,1]
        assert np.isfinite(risks).all()
        base,added,interaction,nonlinear = (risks>.5).T
        rules = dict(rank_alone=dissent,context_support=dissent&added,
                     interaction_support=dissent&interaction, both_support=dissent&interaction&added,
                     only_interaction=dissent&interaction&~added&~nonlinear,
                     corroborated=dissent&interaction&added&nonlinear)
        plans.append(rules)
        by_part[tag] = {z:stats(m) for z,m in rules.items()}
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=r,risks=risks,fold=fold)
        print(tag,by_part[tag]['both_support']['all'],flush=True)
    repeated = {z:stats(np.stack([p[z] for p in plans]).sum(0)>=2) for z in plans[0]}
    REPORT.write_text(json.dumps(dict(partitions=by_part, replicated=repeated,
              method='Refit rank models on exactly the outer training orders used by each sign reversal model. '
              'Fit the risk calibrator on other early bookings within the same outer holdout, so its inputs '
              'and the scored inputs come from identical frozen base models. Replication uses two of three '
              'outer allocations. All comparisons refer to the fifth scored parent and include originally correct cases.'),indent=2)+'\n')
    print(repeated,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
