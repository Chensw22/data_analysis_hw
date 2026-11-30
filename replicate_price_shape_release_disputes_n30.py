"""Verify price/shape exceptions on two more booking allocations against the fourth scored release."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

import convolve_single_purchase_prices_n30 as prices
import hurdle_substitution_shapes_n30 as shapes
from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from cabin_basket_champion_n29 import NAME as FIRST, source
from export_destination_and_zero_errors_n30 import NAME as FOURTH
from paired_view_interactions_n28 import matrices
from reconcile_receipt_evidence_in_disputes_n30 import OUT as PREVIOUS, decisions
from route_consensus_age_receipt_n30 import NAME as THIRD, membership
from tied_cabin_age_releases_n29 import NAME as SECOND

OUT=ART/'nov30_replicate_price_shape_release_disputes'
REPORT=ROOT/'reports/nov23_matched_learning_curve/replicate_price_shape_release_disputes_n30.json'
SEEDS=(73091,73121)
NAMES=('cross_origin_shape','family_price_and_shape')


def run():
    with np.load(ART/'nov30_release_and_protocol_disagreement/aligned.npz') as s:
        ids,y,b=s['ids'],s['y'],s['reference']
        known,later=s['known'],s['later']
        names=['other_common','historical_quiet','release_disagreement','only_one_protocol','split_changed_reference']
        zones={k:s[k] for k in names}
    n=len(y);wrong=y!=b[:n]
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(f.PassengerId.to_numpy(str),ids)
    np.testing.assert_array_equal(f.Transported.iloc[:n].to_numpy(bool),y)
    official=np.stack([source(name,f.iloc[n:])[1] for name in [FIRST,SECOND,THIRD,FOURTH]])
    np.testing.assert_array_equal(official[-1],b[n:])
    np.testing.assert_array_equal((official!=official[-1]).any(0),zones['release_disagreement'][n:])
    assert zones['release_disagreement'][n:].sum()==26
    assert not (zones['only_one_protocol']|zones['split_changed_reference'])[n:].any()
    assert np.all(np.stack(list(zones.values())).sum(0)==1)
    g=f.PassengerId.str[:4].to_numpy();origin=f.HomePlanet.fillna('?').to_numpy(str)
    context,full,x,share,state,paid,mixed=shapes.features(f)
    price_x=np.column_stack(matrices(f))
    fee=f[FEES].to_numpy();complete=np.isfinite(fee).all(1)
    fam=np.zeros_like(fee);fam[:,0]=np.nansum(fee[:,[1,2]],axis=1);fam[:,1]=np.nansum(fee[:,[0,3,4]],axis=1)
    with np.load(PREVIOUS/'aligned.npz') as s:
        for k,v in [('ids',ids),('y',y),('reference',b)]:np.testing.assert_array_equal(s[k],v)
        cols=[s['names'].tolist().index(name) for name in NAMES]
        old=s['ballots'][:,cols]
        np.testing.assert_array_equal(old.sum(0)>=2,np.stack([s['2_'+key] for key in NAMES]))
    OUT.mkdir(exist_ok=True)
    extra=[]
    for seed in SEEDS:
        fold=np.full(n,-1)
        for k,(_,h) in enumerate(GroupKFold(8,shuffle=True,random_state=seed).split(g[:n],groups=g[:n])):fold[h]=k
        all_fold=np.r_[fold,membership(g[n:],str(seed),g[:n],fold)]
        ss=np.full((len(ids),8),np.nan);p=np.full((len(ids),5),np.nan)
        for k in range(8):
            t=np.flatnonzero(fold!=k);q=np.flatnonzero(all_fold==k)
            assert not np.isin(g[t],g[q]).any()
            h=q[paid[q]];m=q[mixed[q]]
            path=OUT/f'{seed}_{k}.npz'
            if not path.exists():
                hh,mm,s,_=shapes.fit(context,full,x,share,state,paid,mixed,origin,y,g,t,q)
                np.testing.assert_array_equal(h,hh);np.testing.assert_array_equal(m,mm)
                v,_,_=prices.fit(price_x,fam,origin,t[complete[t]],y,t[mixed[t]],m)
                np.savez_compressed(path,t=t,labels=y[t],ids=ids[h],mixed_ids=ids[m],shape=s,package=v)
            with np.load(path) as z:
                for key,val in [('t',t),('labels',y[t]),('ids',ids[h]),('mixed_ids',ids[m])]:
                    np.testing.assert_array_equal(z[key],val)
                assert np.isnan(ss[h]).all() and np.isnan(p[m]).all()
                ss[h]=z['shape'];p[m]=z['package']
        np.testing.assert_array_equal(np.isfinite(ss).all(1),paid)
        np.testing.assert_array_equal(np.isfinite(p).all(1),mixed)
        # Item-ticket scores only affect the unused identity rule; the two fixed
        # rules below depend on the flexible shape and the family library only.
        flags=decisions(ss,p,np.full_like(p,np.nan),b,paid,mixed)
        extra.append(np.stack([flags[name] for name in NAMES]))
        print(seed,[(name,count(flags[name][:n],known&zones['release_disagreement'][:n],wrong),
                     int((flags[name][n:]&zones['release_disagreement'][n:]).sum())) for name in NAMES],flush=True)
    extra=np.stack(extra)
    threshold=old.sum(0)>=2
    registered=threshold&extra.all(0)
    controls=dict(original_majority=threshold,new_pair=extra.all(0),original_plus_one=threshold&extra.any(0),
                  original_plus_both=registered)
    controls.update({str(seed):v for seed,v in zip(SEEDS,extra,strict=True)})
    strict=zones['release_disagreement']
    def summary(flag):
        return {k:dict(**count(flag[:n],known&m[:n],wrong),later=count(flag[:n],later&m[:n],wrong),
                       test=int((flag[n:]&m[n:]).sum())) for k,m in zones.items()}
    table={name:{k:summary(v[j]) for k,v in controls.items()} for j,name in enumerate(NAMES)}
    candidates={}
    for j,name in enumerate(NAMES):
        stable=registered[j]&strict
        rows=np.flatnonzero(stable[n:])
        candidates[name]=dict(test_ids=ids[n:][rows].tolist(),test_prior_transport=b[n:][rows].tolist(),
            official_votes=official[:,rows].astype(int).T.tolist(),stable_train_orders=int(np.unique(g[:n][stable[:n]&known]).size),
            selected=bool(len(rows) and table[name]['original_plus_both']['release_disagreement']['fixed']>
                          table[name]['original_plus_both']['release_disagreement']['harmed'] and
                          all(table[name][str(seed)]['release_disagreement']['fixed']>
                              table[name][str(seed)]['release_disagreement']['harmed'] for seed in SEEDS)))
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,reference=b,release_disagreement=strict,names=np.array(NAMES),
                        original=old,additional=extra,registered=registered)
    report=dict(parent_reference='59138979',parent_score=.82534,
                method='Load the test file for each of the four 82.534% submissions and verify every test row '
                'of the fourth reference plus the 26 real file disagreements. Retain the previously specified '
                'price/shape and paired-origin shape disagreement rules. Refit every constituent on two additional '
                'eight-fold whole-booking allocations and use both new fits to confirm the previous majority. '
                'The registered candidate also requires net benefit in each new split of the real disagreement '
                'cohort. The two additional partitions reuse the same training labels; use them to check model '
                'sensitivity, not as independent labeled holdouts.',checks=table,candidates=candidates)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(candidates,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
