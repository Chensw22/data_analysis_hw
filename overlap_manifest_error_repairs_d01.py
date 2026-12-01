"""Reconcile December 1 afternoon hypotheses on identical passengers and current release."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from five_scored_releases_d01 import load
from infer_same_cabin_payers_d01 import OUT as PAYER
from joint_booking_outcomes_d01 import OUT as BOOKING
from smooth_observed_baskets_d01 import OUT as BASKET
from estimate_manifest_information_value_d01 import OUT as MISSING

REPORT = ROOT/'reports/nov23_matched_learning_curve/overlap_manifest_error_repairs_d01.json'
OUT = ART/'dec01_overlap_manifest_error_repairs'


def run():
    ids,y,parent,known,later,_,hard = load()
    n = len(y)
    df = pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(df.PassengerId,ids)
    booking = df.PassengerId.str[:4]
    multi = booking.map(booking.value_counts()).to_numpy()>1
    with np.load(ART/'dec01_compare_new_error_coverage/aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        remaining = hard & ~a['stable'].any(1)
    with np.load(MISSING/'aligned.npz') as a:
        for key,val in [('ids',ids),('parent',parent),('y',y),('remaining',remaining)]:
            np.testing.assert_array_equal(a[key],val)
        info = a['plus_conditional_information']
    def repeated(source,files,policy):
        votes = []
        for name in files:
            with np.load(source/(name+'.npz')) as a:
                np.testing.assert_array_equal(a['ids'],ids)
                np.testing.assert_array_equal(a['y'],y)
                votes.append(policy(a))
        return np.stack(votes).sum(0)>=2
    def payer(a):
        base,_,real,_,sham,_ = ((a['scores']>=.5)!=parent[:,None]).T
        return a['eligible'] & real & ~base & ~sham
    def shares(a):
        base,actual,control = ((a['probabilities']>=.5)!=parent[:,None]).T
        return actual & ~base & ~control
    choices = dict(
        payer=repeated(PAYER,['dec01-payer-70513','dec01-payer-85133','contiguous'],payer),
        joint_booking=repeated(BOOKING,['d01-booking-4523','d01-booking-1087','contiguous'],
                lambda a: multi & ((a['probabilities'][:,2]>=.5)!=parent)),
        missing_information=info,
        share_smoothing=repeated(BASKET,['d01-smooth-18371','d01-smooth-89303','contiguous'],shares))
    support = np.stack(list(choices.values()),axis=1)
    total = support.sum(1)
    zones = dict(all=np.ones(len(ids),bool),shared=hard,previously_uncovered=remaining)
    wrong = parent[:n]!=y
    def stats(rule):
        items = {}
        for name,z in zones.items():
            edit = rule & z
            items[name] = dict(**count(edit[:n],known,wrong),later=count(edit[:n],later,wrong),test=int(edit[n:].sum()))
        return items
    fees = df[FEES].gt(0).to_numpy()
    types = dict(zero_positive_prediction=~fees.any(1)&parent,
                 mixed_negative_prediction=fees[:,[1,2]].any(1)&fees[:,[0,3,4]].any(1)&~parent)
    rules = {f'at_least_{i}':stats(total>=i) for i in range(1,5)}
    without = remaining & (total==0)
    types['other'] = ~(types['zero_positive_prediction']|types['mixed_negative_prediction'])
    inventories = {key:stats(without&m)['previously_uncovered'] for key,m in types.items()}
    assert sum(item['fixed'] for item in inventories.values()) + rules['at_least_1']['previously_uncovered']['fixed']==593
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,parent=parent,previous=remaining,uncovered=without,
                        names=np.array(list(choices)),votes=support)
    result = dict(parent=59142971,source={k:stats(z) for k,z in choices.items()},votes=rules,
                  exclusive={k:stats(z & (total==1)) for k,z in choices.items()},
                  unresolved=stats(without)['previously_uncovered'],unresolved_by_receipt=inventories,
                  interpretation='Source policies are fixed outputs of the individual experiments. '
                  'In the unresolved inventory fixed/harmed mean incorrect/correct passengers in the entire region. '
                  'Voting is descriptive; methods share inputs. Repeated local labels were used to develop earlier choices.')
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    print(rules,result['unresolved'],inventories)


if __name__=='__main__':
    run()
