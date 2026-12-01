"""Measure overlap over the full six-leader agreement population, including previously challenged errors."""
import json

import numpy as np

from age_hazard_evidence_n29 import ROOT,count
from five_scored_releases_d01 import load as old_reference
from inventory_support_model_disagreements_d01 import OUT as FRONTIER
from six_scored_releases_d01 import load

REPORT=ROOT/'reports/nov23_matched_learning_curve/compare_all_six_leader_misses_d01.json'


def run():
    ids,y,current,known,later,six,hard=load()
    old=old_reference()[2]
    n=len(y)
    wrong=y!=current[:n]
    with np.load(FRONTIER/'aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        np.testing.assert_array_equal(a['parent'],old)
        names=list(a['names'])
        # Historical flags are objections to the fifth file. Convert them to absolute
        # candidate labels first so the disagreement population is scored correctly.
        absolute=old[:,None]^a['votes']
        objection=absolute!=current[:,None]
        previous=a['previous']
    degree=objection.sum(1)
    areas=dict(all=np.ones(len(ids),bool),six_agree=six,leader_disagreement=~six,
               previously_tracked=six&previous,other_six_agreement=six&~previous)
    def stats(v):
        return {k:dict(**count(v[:n],known&m[:n],wrong),later=count(v[:n],later&m[:n],wrong),
                       test=int((m[n:]&v[n:]).sum())) for k,m in areas.items()}
    total=stats(np.ones(len(ids),bool))
    unseen=stats(degree==0)
    rules={str(i):stats(degree>=i) for i in range(1,len(names)+1)}
    for k in areas:
        for name in ('fixed','harmed','test'):
            assert total[k][name]==rules['1'][k][name]+unseen[k][name]
    assert (hard&~(six&(degree==0))).sum()==0
    result=dict(reference=59194640,accounted=total,not_challenged=unseen,number_of_challengers=rules,
                individual={name:stats(objection[:,j]) for j,name in enumerate(names)},
                method='Use the union and repeated agreement of five completed model families over every one '
                'of the 8,532 replayable passengers; report all six-leader common decisions separately from '
                'earlier targeted and non-targeted regions. Unchallenged rows are compared with their actual '
                'training outcomes. Test counts describe coverage, not errors. Fixed/harmed in accounted and '
                'not_challenged correspond to incorrect/correct incumbent decisions.')
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    for key in areas:
        print(key,total[key],rules['1'][key],rules['3'][key],unseen[key])


if __name__=='__main__':
    run()
