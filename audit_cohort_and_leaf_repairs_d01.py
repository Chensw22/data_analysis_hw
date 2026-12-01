"""Compare overlapping cohort and tree-structure corrections on the scored release."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import FEES, ROOT, count
from audit_geographic_repairs_by_passenger_d01 import stable
from learn_replicated_cohort_reliability_d01 import OUT as COHORT
from locate_incumbent_errors_in_tree_leaves_d01 import OUT as ERROR_TREES, TAGS
from refit_tree_leaf_readouts_d01 import OUT as LABEL_TREES
from scored_missing_receipts_d01 import load

REPORT=ROOT/'reports/nov23_matched_learning_curve/audit_cohort_and_leaf_repairs_d01.json'


def accepted(path,ids,y,parent,key):
    with np.load(path/'actions.npz') as archive:
        np.testing.assert_array_equal(ids,archive['ids'])
        np.testing.assert_array_equal(y,archive['y'])
        np.testing.assert_array_equal(parent,archive['parent'])
        return archive[key]


def run():
    ids,y,parent,known,late,common,quiet,_=load()
    n=len(y)
    records=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,records.PassengerId)
    charges=records[FEES].gt(0).to_numpy()
    zero=(~charges.any(1))&parent
    mixed=charges[:,[1,2]].any(1)&charges[:,[0,3,4]].any(1)&~parent
    rules={
        'outcome_tree_leaves':accepted(LABEL_TREES,ids,y,parent,'new_joint'),
        'error_tree_leaves':stable(ERROR_TREES,TAGS,'joint_increment',ids,y),
        'cohort_reliability':accepted(COHORT,ids,y,parent,'novel_joint'),
    }
    wrong=y!=parent[:n]
    scopes=dict(all=np.ones(len(ids),bool), common=common, persistent=quiet,
                zero_positive=zero, mixed_negative=mixed, persistent_zero=quiet&zero,
                persistent_mixed=quiet&mixed)
    def stats(flag):
        return {name:dict(**count(flag[:n],m[:n]&known,wrong),late=count(flag[:n],m[:n]&late,wrong),
                          test=int((flag[n:]&m[n:]).sum())) for name,m in scopes.items()}
    observed=np.stack(list(rules.values()))
    degree=observed.sum(0)
    pools=dict(union=degree>0, two_or_more=degree>=2,
               tree_and_cohort=rules['cohort_reliability']&observed[:2].any(0),
               untouched=degree==0)
    result={'reference':59199611, 'population':stats(np.ones(len(ids),bool)),
            'sources':{name:stats(v) for name,v in rules.items()},
            **{name:stats(v) for name,v in pools.items()},
            'method':'Each source repeats across at least two previously fixed booking partitions. '
                     'The two tree sources use related model families. Report their shared evidence and the '
                     'separate evidence when the cohort-calibration method corroborates a tree. In the '
                     'population and untouched counts, fixed/harmed describe baseline errors/correct decisions.'}
    for area in scopes:
        for name in ('fixed','harmed','test'):
            assert result['population'][area][name]==result['union'][area][name]+result['untouched'][area][name]
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    for name in pools:
        print(name,result[name]['all'],result[name]['common'],result[name]['persistent'])


if __name__=='__main__':
    run()
