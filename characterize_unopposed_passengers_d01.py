"""Characterize every remaining shared error and its correct controls using actual passenger fields."""
import json

import numpy as np
import pandas as pd
from scipy.stats import beta

from age_hazard_evidence_n29 import FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from map_new_models_across_all_shared_misses_d01 import OUT as PANEL
from six_scored_releases_d01 import load

REPORT=ROOT/'reports/nov23_matched_learning_curve/characterize_unopposed_passengers_d01.json'


def run():
    ids,y,base,known,later,six,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    groups=frame.PassengerId.str[:4]
    size=groups.map(groups.value_counts())
    cab=frame.Cabin.str.split('/',expand=True)
    with np.load(PANEL/'aligned.npz') as z:
        np.testing.assert_array_equal(ids,z['ids'])
        np.testing.assert_array_equal(base,z['parent'])
        area=z['previous']&z['unchallenged']
    wrong=y!=base[:n]
    def describe(mask):
        return dict(errors=int((known&mask[:n]&wrong).sum()),correct=int((known&mask[:n]&~wrong).sum()),
                    late_errors=int((later&mask[:n]&wrong).sum()),test=int(mask[n:].sum()))
    bills=frame[FEES].gt(0)
    retail=bills.iloc[:,[1,2]].any(axis=1).to_numpy()
    service=bills.iloc[:,[0,3,4]].any(axis=1).to_numpy()
    categories={'zero':~(retail|service),'retail_only':retail&~service,'personal_only':service&~retail,'both':service&retail}
    cases={label:{str(direction):describe(area&sel&(base==direction)) for direction in [False,True]}
           for label,sel in categories.items()}
    assert sum(v['errors'] for row in cases.values() for v in row.values())==describe(area)['errors']
    fields=frame[['HomePlanet','Destination','CryoSleep','VIP','Age',*FEES]].copy()
    fields['release_prediction']=base
    schemas={'personal_and_bills':list(fields)}
    fields['deck'],fields['side']=cab[0],cab[2]
    schemas['plus_deck_side']=list(fields)
    fields['room_number']=pd.to_numeric(cab[1])
    fields['party_size']=size
    schemas['plus_room_number_and_party_size']=list(fields)
    known_area=np.r_[known,np.zeros(len(ids)-n,bool)]&area
    rows=np.flatnonzero(known_area)
    truth=np.r_[y,np.zeros(len(ids)-n,bool)]
    results={}
    for schema,cols in schemas.items():
        code=fields.groupby(cols,dropna=False,sort=False).ngroup().to_numpy()
        total_error_floor=0
        matched=np.zeros(len(ids),bool)
        opposite=np.zeros(len(ids),bool)
        for _,subset in pd.Series(rows).groupby(code[rows]):
            subset=subset.to_numpy()
            labels=truth[subset]
            total_error_floor+=int(min(labels.sum(),len(subset)-labels.sum()))
            by_order=pd.DataFrame(dict(g=groups.iloc[subset].to_numpy(),positive=labels)).groupby('g').positive
            sizes=groups.iloc[subset].map(by_order.size()).to_numpy()
            positive=groups.iloc[subset].map(by_order.sum()).to_numpy()
            other_positive=labels.sum()-positive
            other_total=len(subset)-sizes
            matched[subset]=other_total>0
            opposite[subset]=np.where(labels,other_total-other_positive,other_positive)>0
        assert np.all(~opposite|matched)
        # Separate the descriptive collision count above from a deployable rule.
        # Other earlier bookings with the exact same fields vote once per order.
        decisions=[]
        for tag in ('twins-72689','twins-35771','contiguous'):
            fold=groups.astype(int).to_numpy()*4//(groups.astype(int).max()+1) if tag=='contiguous' else allocation(groups,tag,4)
            flip=np.zeros(len(ids),bool)
            for k in range(4):
                t=np.flatnonzero(known_area & (fold!=k) & ~np.isin(groups,np.unique(groups[:n][later])))
                q=np.flatnonzero(area&(fold==k))
                assert not np.isin(groups[t],groups[q]).any()
                donors=pd.DataFrame(dict(code=code[t],g=groups[t],error=wrong[t])).groupby(['code','g']).error.mean()
                counts=donors.groupby(level='code').agg(['size','sum']).reindex(code[q]).fillna(0)
                yes=counts['sum'].to_numpy()
                num=counts['size'].to_numpy()
                # Fractional votes average all passengers from the same source order.
                flip[q]=(num>=2)&(beta.ppf(.10,1+yes,1+num-yes)>.5)
            decisions.append(flip)
        action=np.stack(decisions).sum(0)>=2
        results[schema]=dict(fields=cols,optimistic_minimum_errors_for_identical_keys=total_error_floor,
               other_order_match=count(matched[:n],known,wrong),
               other_order_opposite_outcome=count(opposite[:n],known,wrong),
               repeated_majority_with_shrinkage=dict(**count(action[:n],known,wrong),
                   late=count(action[:n],later,wrong),test=int(action[n:].sum())))
    report=dict(reference=59194640,population=describe(area),spending_and_prediction=cases,
              party_sizes={label:describe(area&sel) for label,sel in
                          dict(solo=size.eq(1),pair=size.eq(2),larger=size.ge(3)).items()},exact_fields=results,
              method='Analyze only passengers whom six scored files and all applicable old/new challengers '
              'agree on. Include all known correct controls. Exact keys preserve missingness and include '
              'the incumbent decision. The empirical error floor is specific to each key and this local '
              'population, not a competition limit. Descriptive opposite outcomes require another booking. '
              'For the replay use only other early bookings, one fractional vote per matching booking; '
              'require at least two and the lower 10th percentile of a Beta(1+errors,1+correct) distribution above 0.5.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(report['population'],cases,{k:(v['optimistic_minimum_errors_for_identical_keys'],v['other_order_opposite_outcome'],v['repeated_majority_with_shrinkage']) for k,v in results.items()})


if __name__=='__main__':
    run()
