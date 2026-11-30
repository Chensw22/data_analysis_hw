"""Test pre-specified fixed-budget receipt disagreements outside the historical quiet population."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from convolve_exclusive_family_prices_n30 import OUT as FAMILY
from convolve_single_purchase_prices_n30 import OUT as ITEM
from hurdle_substitution_shapes_n30 import OUT as SHAPE
from map_release_and_protocol_disagreement_n30 import OUT as DISPUTE
from parity_receipt_conditioning_n30 import OUT as SPLITS

OUT=ART/'nov30_receipt_evidence_in_disputes'
REPORT=ROOT/'reports/nov23_matched_learning_curve/reconcile_receipt_evidence_in_disputes_n30.json'
RULES=('cross_origin_shape','family_price_and_shape','actual_service_identity','within_exclusive_family')


def decisions(c,f,i,b,paid,mixed):
    sign=np.where(b,-1.,1.)[:,None]
    direct,actual,_,hurdle,loc,shape,loc_else,shape_else=(c*sign).T
    _,family_total,_,_,family_all=(f*sign).T
    _,_,_,_,item_all=(i*sign).T
    # Demand at least one actual crossing, not just a relative improvement of
    # two classifiers which already asked for the identical change.
    shapes=(shape>0)&(shape_else>0)
    price_and_shape=(family_all>0)&(shape>0)
    identity=(actual>0)&(item_all>0)
    return dict(
        direct_share_control=paid&(direct>0), direct_named_control=paid&(actual>0),
        occurrence_control=paid&(hurdle>0),
        cross_origin_shape=mixed&shapes&(shape>loc)&(shape_else>loc_else)&((loc<=0)|(loc_else<=0)),
        family_price_and_shape=mixed&price_and_shape&(family_all>family_total)&(shape>loc)&
                               ((family_total<=0)|(loc<=0)),
        actual_service_identity=mixed&identity&(actual>direct)&(item_all>family_all)&
                                ((direct<=0)|(family_all<=0)),
        within_exclusive_family=paid&~mixed&(actual>0)&(direct<=0)&(hurdle>0))


def order_interval(flag,wrong,groups):
    i=np.flatnonzero(flag)
    if not len(i):return dict(orders=0,gain=0,interval=[0,0],positive_orders=0,negative_orders=0)
    _,g=np.unique(groups[i],return_inverse=True)
    outcome=np.bincount(g,weights=np.where(wrong[i],1,-1))
    rng=np.random.default_rng(62149)
    # Include zero-gain orders in the full booking population via multiplicity
    # draws from the multinomial (plus an aggregate cell for unchanged bookings).
    total=len(np.unique(groups));m=len(outcome)
    prob=np.r_[np.full(m,1/total),(total-m)/total]
    gain=rng.multinomial(total,prob,size=10000)[:,:m]@outcome
    return dict(orders=m,gain=int(outcome.sum()),interval=np.quantile(gain,[.025,.975]).tolist(),
                positive_orders=int((outcome>0).sum()),negative_orders=int((outcome<0).sum()))


def run():
    with np.load(DISPUTE/'aligned.npz') as p:
        ids,y,b=p['ids'],p['y'],p['reference']
        known,later=p['known'],p['later']
        other,quiet=p['other_common'],p['historical_quiet']
        disputed=p['release_disagreement']
        different=p['only_one_protocol']|p['split_changed_reference']
    n=len(y);wrong=y!=b[:n]
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/k) for k in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(f.PassengerId.to_numpy(str),ids)
    np.testing.assert_array_equal(f.Transported.to_numpy()[:n].astype(bool),y)
    g=f.PassengerId.str[:4].to_numpy();idx=pd.Index(ids)
    pos=f[FEES].gt(0).to_numpy();paid=pos.any(1)
    mixed=pos[:,[1,2]].any(1)&pos[:,[0,3,4]].any(1)
    zones=dict(all=np.ones(len(ids),bool),other_common=other,historical_quiet=quiet,
               other_common_positive=other&paid,other_common_mixed=other&mixed,other_common_exclusive=other&paid&~mixed,
               outside_other=~other,release_disagreement=disputed,local_only_disagreement=different,
               other_to_transport=other&~b,other_to_nontransport=other&b)
    inventory={k:dict(rows=int((z[:n]&known).sum()),errors=int((z[:n]&known&wrong).sum()),test=int(z[n:].sum()))
               for k,z in zones.items()}
    assert inventory['other_common']==dict(rows=2946,errors=798,test=1540)
    def summary(flag):
        return {k:dict(**count(flag[:n],known&z[:n],wrong),test=int((z[n:]&flag[n:]).sum()),
                       later=count(flag[:n],later&z[:n],wrong)) for k,z in zones.items()}
    OUT.mkdir(exist_ok=True)
    votes={};report={};subfolds={}
    for tag in ('random','ordered','extra'):
        c=np.full((len(ids),8),np.nan)
        fp=np.full((len(ids),5),np.nan);ip=fp.copy()
        folds=np.full(len(ids),-1)
        for k in range(8):
            with np.load(SPLITS/f'{tag}_{k}.npz') as p:
                t=p['t'];qs=idx.get_indexer(p['ids']);np.testing.assert_array_equal(p['labels'],y[t])
            assert (qs>=0).all() and not np.isin(g[t],g[qs]).any() and (folds[qs]==-1).all()
            np.testing.assert_array_equal(np.sort(np.r_[t,qs[qs<n]]),np.arange(n))
            folds[qs]=k
            for dest,arr,folder in [(qs[paid[qs]],c,SHAPE),(qs[mixed[qs]],fp,FAMILY),(qs[mixed[qs]],ip,ITEM)]:
                with np.load(folder/f'{tag}_{k}.npz') as p:
                    for key,v in [('ids',ids[dest]),('t',t),('labels' if folder==SHAPE else 'y',y[t])]:
                        np.testing.assert_array_equal(p[key],v)
                    arr[dest]=p['scores']
        np.testing.assert_array_equal(np.isfinite(c).all(1),paid)
        np.testing.assert_array_equal(np.isfinite(fp).all(1),mixed)
        np.testing.assert_array_equal(np.isfinite(ip).all(1),mixed)
        np.testing.assert_array_equal(fp[mixed,0],ip[mixed,0])
        assert (folds>=0).all()
        votes[tag]=decisions(c,fp,ip,b,paid,mixed)
        report[tag]={k:summary(v) for k,v in votes[tag].items()}
        subfolds[tag]={k:[count(v[:n],known&other[:n]&(folds[:n]==j),wrong) for j in range(8)]
                       for k,v in votes[tag].items() if k in RULES}
    stable={}
    for k in votes['random']:
        support=np.stack([v[k] for v in votes.values()]).sum(0)
        for m in (2,3):stable[f'{m}_{k}']=support>=m
    report['replicated']={k:summary(v) for k,v in stable.items()}
    clustered={k:order_interval(v[:n]&known&other[:n],wrong,g[:n]) for k,v in stable.items() if k[2:] in RULES}
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,reference=b,other_common=other,
                        names=np.array(RULES),ballots=np.stack([np.stack([z[k] for k in RULES]) for z in votes.values()]),
                        **stable)
    REPORT.write_text(json.dumps(dict(inventory=inventory,results=report,order_bootstrap=clustered,
        within_other_per_held_fold=subfolds,method='Pair the exact same held-booking training/query IDs for '
        'all three models and all three allocations. Sign every score against the fourth scored release. '
        'Three mixed-family increment hypotheses are set before reading outcomes: flexible receipt shape against a '
        'same-mean model must replicate on the other origins; shape and the independently learned '
        'single-family price allocation must each improve over their own fixed-budget controls; or restoring '
        'actual facility identities to a share-only model and distinguishing five ticket menus instead of '
        'two family menus must both support one direction. At least one control must actually reverse '
        'its decision. Examine corrections independently within and outside the 2,946-row common region. '
        'The two-of-three and three-of-three decisions are repeated fits on the same labels; booking '
        'bootstrap intervals are descriptive. For exclusive-family receipts, separately test if revealing '
        'which individual services were purchased reverses the total/share control and agrees with the '
        'independent hurdle decision. This complementary hypothesis was specified before evaluating exclusive-family rows.'),indent=2)+'\n')
    for k in RULES:
        print(k,[(tag,report[tag][k]['other_common']) for tag in votes],
              report['replicated']['2_'+k]['other_common'],clustered['2_'+k],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
