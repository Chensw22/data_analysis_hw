"""Select position-aware predictions only for berths bracketed by other labelled bookings."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ART, ROOT, count
from five_scored_releases_d01 import load
from locate_unresolved_after_pair_training_d01 import OUT as PREVIOUS
from suppress_manifest_order_shortcuts_d01 import OUT as NETWORK,TAGS

OUT = ART/'dec01_route_by_observed_berth_support'
REPORT = ROOT/'reports/nov23_matched_learning_curve/route_by_observed_berth_support_d01.json'


def gaps(position, group, learn, ask):
    order = learn[np.argsort(position[learn],kind='stable')]
    values = position[order]
    left = np.searchsorted(values,position[ask],side='right')-1
    right = np.searchsorted(values,position[ask],side='left')
    # Remove the entire query booking when estimating gaps for a training passenger.
    a,b = np.full(len(ask),np.inf),np.full(len(ask),np.inf)
    for delta in range(9):
        il = left-delta
        ir = right+delta
        vl = np.flatnonzero(il>=0)
        vr = np.flatnonzero(ir<len(order))
        kl = vl[group[order[il[vl]]]!=group[ask[vl]]]
        kr = vr[group[order[ir[vr]]]!=group[ask[vr]]]
        a[kl] = np.minimum(a[kl],position[ask[kl]]-values[il[kl]])
        b[kr] = np.minimum(b[kr],values[ir[kr]]-position[ask[kr]])
    return np.maximum(a,b)


def eligible(position, group, lane, train, query):
    active = np.zeros(len(query),bool)
    percentile = np.zeros(len(query))
    for zone in np.unique(lane[query]):
        if zone=='?':
            continue
        learn = train[lane[train]==zone]
        loc = np.flatnonzero(lane[query]==zone)
        if len(learn)<5:
            continue
        reference = gaps(position,group,learn,learn)
        finite = np.sort(reference[np.isfinite(reference)])
        if not len(finite):
            continue
        gap = gaps(position,group,learn,query[loc])
        # Empirical upper-tail probability of this interpolation span under leave-one-booking-out.
        support = (1+len(finite)-np.searchsorted(finite,gap,side='left'))/(1+len(finite))
        support[~np.isfinite(gap)] = 0.
        percentile[loc] = support
        active[loc] = support>=.05
    return active,percentile


def run():
    ids,y,b,known,later,_,_ = load()
    n = len(y)
    f = pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,f.PassengerId)
    group = f.PassengerId.str[:4].to_numpy()
    cabin = f.Cabin.str.split('/',expand=True)
    lane = (cabin[0]+cabin[2]).fillna('?').to_numpy(str)
    pos = pd.to_numeric(cabin[1]).to_numpy()
    with np.load(PREVIOUS/'aligned.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        remaining = a['new']
    def tally(flag):
        wrong = b[:n]!=y
        return dict(all=count(flag[:n],known,wrong),later=count(flag[:n],later,wrong),
                    unresolved=count(flag[:n],known&remaining[:n],wrong),test=int(flag[n:].sum()),
                    test_unresolved=int((flag[n:]&remaining[n:]).sum()))
    OUT.mkdir(exist_ok=True)
    partitions = {}
    plans = []
    test_ids = np.arange(n,len(ids))
    official,quantile = eligible(pos,group,lane,np.arange(n),test_ids)
    for tag in TAGS:
        with np.load(NETWORK/f'{tag}.npz') as a:
            np.testing.assert_array_equal(a['ids'],ids)
            scores,fold = a['scores'],a['fold']
        active = np.zeros(len(ids),bool)
        support = np.zeros(len(ids))
        for k in range(4):
            t = np.flatnonzero(fold[:n]!=k)
            q = np.flatnonzero(fold==k)
            assert not np.isin(group[t],group[q]).any()
            active[q],support[q] = eligible(pos,group,lane,t,q)
        plain,masked,adversarial,location,_ = scores.T
        blend = np.minimum(1,support/.05)
        hard = np.where(active,location,masked)
        smooth = blend*location+(1-blend)*masked
        opposite = np.where(active,masked,location)
        regular = np.where(active,location,adversarial)
        votes = np.c_[plain,masked,adversarial,location,hard,smooth,opposite,regular]>=.5
        against = votes!=b[:,None]
        crossing = against[:,4]&~against[:,0]
        rules = dict(route_all=against[:,4],route_cross=crossing,route_confirmed=crossing&against[:,5]&against[:,7],
                     route_unique=crossing&~against[:,6],bracketed_cross=crossing&active,
                     unbracketed_cross=crossing&~active)
        plans.append(rules)
        correct = votes[:n]==y[:,None]
        partitions[tag] = dict(positional_support=int(active[:n].sum()),test_support=int(active[n:].sum()),
                 support_when_using_all_training=int(official.sum()),correct=correct.sum(0).tolist(),
                 correct_inside=correct[active[:n]].sum(0).tolist(),correct_outside=correct[~active[:n]].sum(0).tolist(),
                 actions={k:tally(v) for k,v in rules.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,active=active,support=support,votes=votes,fold=fold)
    repeated = {k:tally(np.stack([p[k] for p in plans]).sum(0)>=2) for k in plans[0]}
    REPORT.write_text(json.dumps(dict(partitions=partitions,repeated=repeated,
         official_support=dict(total=len(official),qualified=int(official.sum()),missing_cabin=int((lane[n:]=='?').sum()),
                               recorded_but_unsupported=int(((lane[n:]!='?')&~official).sum())),
         columns=['ordinary','masked','adversarial','predict_order','geographic_route','soft_route','reversed_route','regularized_route'],
         method='Compare observed berth numbers within the exact deck and ship side. Bracketing distance is '
         'the maximum gap to a distinct training booking on either side. Use the empirical leave-one-booking-out '
         'upper-tail probability within each lane. At least .05 selects the location-aware model. Missing or '
         'unsupported berths use the position-masked model. Membership uses no outcomes. The training-label '
         'availability for the actual test distribution is measured separately.'),indent=2)+'\n')
    print('official qualified',official.sum(),len(official))
    print([(z,partitions[z]['positional_support'],partitions[z]['correct']) for z in TAGS],repeated,flush=True)


if __name__=='__main__':
    run()
