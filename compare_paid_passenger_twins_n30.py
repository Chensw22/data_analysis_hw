"""Compare paid travellers from different bookings with the same itinerary and service-use pattern."""
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from replicate_common_manifest_twins_n30 import allocations, policies
from tabicl_pair_evidence_n30 import TAGS

OUT = ART / 'nov30_paid_passenger_twins'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/compare_paid_passenger_twins_n30.json'


def build(frame):
    cab = frame.Cabin.str.split('/', expand=True)
    costs = frame[FEES]
    # Equal registration, deck/side and the exact zero/missing/positive pattern.
    tab = frame[['HomePlanet','Destination','CryoSleep','VIP']].copy()
    tab = tab.assign(deck=cab[0], side=cab[2], age_missing=frame.Age.isna())
    for col in FEES:
        tab[col] = np.where(costs[col].isna(), -1, costs[col].gt(0).astype(int))
    key = tab.groupby(list(tab),dropna=False,sort=False).ngroup().to_numpy()
    age = frame.Age.fillna(0).to_numpy()[:,None] / 10
    amounts = np.log1p(costs.fillna(0).to_numpy())
    return key,age,amounts


def nearest(d, target, order):
    # Remove duplicate votes from the same order and give the five nearest
    # independent bookings equal weight. Average exact ties at the fifth distance.
    _, ir = np.unique(order,return_inverse=True)
    dist = np.full((len(d),ir.max()+1),np.inf)
    for j in range(d.shape[1]):
        dist[:,ir[j]] = np.minimum(dist[:,ir[j]],d[:,j])
    nearest_in_booking = d == dist[:,ir]
    ballot = np.zeros_like(dist)
    den = np.zeros_like(dist)
    for j in range(d.shape[1]):
        ballot[:,ir[j]] += nearest_in_booking[:,j] * target[j]
        den[:,ir[j]] += nearest_in_booking[:,j]
    size = min(5,dist.shape[1])
    threshold = np.partition(dist,size-1,axis=1)[:,size-1]
    keep = dist <= threshold[:,None]
    return ((ballot / den) * keep).sum(1) / keep.sum(1)


def main():
    f = pd.concat([pd.read_csv(ROOT / 'data/raw' / v) for v in ('train.csv','test.csv')],ignore_index=True)
    with np.load(ART / 'nov30_release_and_protocol_disagreement/aligned.npz') as a:
        ids,y,b,known,later = (a[k] for k in ('ids','y','reference','known','later'))
        common = a['historical_quiet'] | a['other_common']
        scope = common & ~(a['votes'].sum(0) >= 2).any(1)
    np.testing.assert_array_equal(f.PassengerId.to_numpy(str),ids)
    n = len(y)
    paid = f[FEES].gt(0).any(axis=1).to_numpy()
    key,age,amount = build(f)
    g = f.PassengerId.str[:4].to_numpy()
    tags = (*TAGS,'50789','62081')
    out = []
    for tag in tags:
        v = np.zeros((len(ids),3),bool)
        eligible = np.zeros(len(ids),bool)
        for t,q in allocations(tag,ids,y,g):
            assert not np.isin(g[t],g[q]).any()
            qt = q[paid[q]]
            tt = t[paid[t]]
            for cell in np.intersect1d(key[qt],key[tt]):
                ask = qt[key[qt] == cell]
                bank = tt[key[tt] == cell]
                if len(np.unique(g[bank])) < 2:
                    continue
                eligible[ask] = True
                ad = cdist(age[ask],age[bank],'sqeuclidean')
                amt = cdist(amount[ask],amount[bank],'sqeuclidean')
                # Same training-set multivariate receipts, randomly assigned within the
                # exact observed stratum, with query receipts held fixed.
                sham = np.random.default_rng(76117 + cell).permutation(len(bank))
                for j,d in enumerate((ad,ad+amt,ad+amt[:,sham])):
                    rate = nearest(d,y[bank],g[bank])
                    v[ask,j] = np.where(b[ask],rate < .5,rate > .5)
        assert not v[~eligible].any()
        out.append(v)
    raw = np.stack(out)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'aligned.npz',ids=ids,y=y,reference=b,votes=raw,scope=scope)
    rules = dict(any_real=raw[:,:,1], new_vs_age=raw[:,:,1] & ~raw[:,:,0],
                 only_real=raw[:,:,1] & ~raw[:,:,0] & ~raw[:,:,2])
    def measure(v,m):
        f = v & m
        return dict(all=count(f[:n],known,y!=b[:n]),later=count(f[:n],later,y!=b[:n]),test=int(f[n:].sum()))
    areas = dict(all=paid, four_agree=common & paid, fully_unopposed=scope & paid)
    result = {name:{plan:{k:measure(v,m) for k,m in areas.items()} for plan,v in policies(bank).items()}
              for name,bank in rules.items()}
    result['method'] = ('Exact same registration, deck, side, age-missing state and zero/missing/positive service '
                        'pattern. Compare five nearest other training bookings by age only, age and actual log '
                        'charges, or age and scrambled charges. No test labels or within-booking labels are used. '
                        'A decade and one natural-log unit have unit distance. Separate this test from the '
                        'exact-match experiment by restricting the current mechanism to positive spenders.')
    REPORT.write_text(json.dumps(result, indent=2) + '\n')
    print({k:{p:v[p]['fully_unopposed'] for p in ('original','extra_one','extra_two','original_plus_both')}
           for k,v in result.items() if k != 'method'},flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        main()
