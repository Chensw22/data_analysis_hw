"""Replicate hard weighting on symmetric trees with native categorical passenger features."""
import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import expit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from exaone_validation_data import CATEGORICAL, compact_features
from five_scored_releases_d01 import load
from locate_unresolved_after_pair_training_d01 import OUT as PREVIOUS
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from weight_reducible_passenger_losses_d01 import OUT as LEAF, TAGS

OUT=ART/'dec01_catboost_hard_weight_replication'
REPORT=ROOT/'reports/nov23_matched_learning_curve/replicate_hard_weights_on_catboost_d01.json'


def service_fields(f):
    x=compact_features(f)
    group=f.PassengerId.str[:4]
    x['OrderSize']=group.map(group.value_counts())
    x['MemberNumber']=f.PassengerId.str[5:].astype(int)
    x['Occupancy']=f.Cabin.map(f.Cabin.value_counts())
    costs=f[FEES]
    x['TotalBill']=costs.sum(axis=1,min_count=1)
    x['BilledServices']=costs.gt(0).sum(axis=1)
    x['MissingServices']=costs.isna().sum(axis=1)
    for col in FEES:
        observed=costs[col].notna().astype(int)
        peer_count=observed.groupby(group).transform('sum')-observed
        expense=costs[col].fillna(0)
        x[col+'_other_mean']=(expense.groupby(group).transform('sum')-expense)/peer_count.replace(0,np.nan)
    return x


def run():
    ids,y,parent,known,later,_,_=load()
    n=len(y)
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/name) for name in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,f.PassengerId)
    with np.load(PREVIOUS/'aligned.npz') as a:
        np.testing.assert_array_equal(a['parent'],parent)
        np.testing.assert_array_equal(a['ids'],ids)
        region=a['new']
    g=f.PassengerId.str[:4].to_numpy()
    charge=f[FEES].gt(0).to_numpy()
    paid=charge.any(1)
    areas=dict(all=np.ones(len(ids),bool),remaining=region,zero=region&~paid&parent,
               mixed=region&charge[:,[1,2]].any(1)&charge[:,[0,3,4]].any(1)&~parent)
    def stats(action):
        return {k:dict(**count(action[:n],m[:n]&known,y!=parent[:n]),later=count(action[:n],m[:n]&later,y!=parent[:n]),
                       test=int((m[n:]&action[n:]).sum())) for k,m in areas.items()}
    x=service_fields(f)
    ordinary=np.column_stack(matrices(f))
    tagged={}
    audits=[]
    OUT.mkdir(exist_ok=True)
    for part,tag in enumerate(TAGS):
        with np.load(LEAF/(tag+'.npz')) as ap:
            np.testing.assert_array_equal(ids,ap['ids'])
            np.testing.assert_array_equal(y,ap['y'])
            fold=ap['fold']
            leaf=ap['scores'][:,:2]
        inner=allocation(g,tag+'inner',4)
        scores=np.full((len(ids),3),np.nan)
        for k in range(5):
            t=np.flatnonzero(fold[:n]!=k)
            q=np.flatnonzero(fold==k)
            assert not np.isin(g[t],g[q]).any()
            path=OUT/f'{tag}_{k}.npz'
            if not path.exists():
                pilot=np.full(len(t),np.nan)
                for j in range(4):
                    donor=t[inner[t]!=j]
                    subset=inner[t]==j
                    held=t[subset]
                    assert not np.isin(g[held],g[donor]).any()
                    pilot[subset]=boost().fit(ordinary[donor],y[donor]).predict_proba(ordinary[held])[:,1]
                assert np.isfinite(pilot).all()
                weight=1+3*(np.where(y[t],1-pilot,pilot))
                weight/=weight.mean()
                # Keep the number and aggregate weight of positives and negatives, for paid/unpaid separately.
                sham=weight.copy()
                rng=np.random.default_rng(35883+part*5+k)
                for code in np.unique(2*y[t]+paid[t]):
                    use=(2*y[t]+paid[t])==code
                    sham[use]=rng.permutation(weight[use])
                pred=[]
                for w in (np.ones(len(t)),weight,sham):
                    mdl=CatBoostClassifier(iterations=320,learning_rate=.055,depth=6,l2_leaf_reg=5,
                        one_hot_max_size=12,cat_features=CATEGORICAL,thread_count=2,random_seed=71711,
                        verbose=False,allow_writing_files=False)
                    mdl.fit(x.iloc[t],y[t].astype(int),sample_weight=w)
                    pred.append(mdl.predict(x.iloc[q],prediction_type='RawFormulaVal'))
                np.savez_compressed(path,ids=ids[q],t=t,y=y[t],scores=np.stack(pred,axis=1))
            with np.load(path) as z:
                np.testing.assert_array_equal(ids[q],z['ids'])
                np.testing.assert_array_equal(t,z['t'])
                np.testing.assert_array_equal(y[t],z['y'])
                scores[q]=z['scores']
        assert np.isfinite(scores).all()
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,scores=scores,leaf=leaf)
        cat_base,cat_hard,sham=((scores>=0)!=parent[:,None]).T
        leaf_base,leaf_hard=((leaf>=0)!=parent[:,None]).T
        policies=dict(cat_hard=cat_hard,cat_increment=cat_hard&~cat_base,
            cat_only=cat_hard&~cat_base&~sham, both_hard=cat_hard&leaf_hard,
            both_increment=(cat_hard&~cat_base)&(leaf_hard&~leaf_base),
            at_least_one_increment=(cat_hard&leaf_hard)&(~cat_base|~leaf_base),
            both_reject_placebo=cat_hard&leaf_hard&(~cat_base|~leaf_base)&~sham)
        audits.append(policies)
        paired={}
        for j,name in [(1,'reweighted'),(2,'shuffled')]:
            old=scores[:n,0]>=0
            flip=old!=(scores[:n,j]>=0)
            paired[name]=dict(**count(flip,np.ones(n,bool),old!=y),
                fold_net=[int(np.sum(flip[fold[:n]==i]*np.where(old[fold[:n]==i]!=y[fold[:n]==i],1,-1))) for i in range(5)])
        tagged[tag]=dict(accuracy=((scores[:n]>=0)==y[:,None]).mean(0).tolist(),brier=np.square(expit(scores[:n])-y[:,None]).mean(0).tolist(),
            paired=paired,against_parent={k:stats(v) for k,v in policies.items()})
        print(tag,tagged[tag]['accuracy'],paired,flush=True)
    repeated={n:stats(np.stack([p[n] for p in audits]).sum(0)>=2) for n in audits[0]}
    REPORT.write_text(json.dumps(dict(partitions=tagged,repeated=repeated,columns=['ordinary','hard_weight','shuffled_weight'],
        method='CatBoost symmetric trees, native categorical features plus bill and booking context; no names. '
        'Replicate exact outer partitions and same inner LightGBM hard-example probabilities. '
        'Shuffle weights within each training outcome and paid/unpaid status as a negative control. '
        'Count pointwise outcomes and fifth-file changes independently. Test decisions are fold models.'),indent=2)+'\n')
    print(repeated,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
