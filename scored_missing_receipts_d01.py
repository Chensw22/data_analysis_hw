"""Replay the new 82.651% submission and verify the archived test decisions."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ART, ROOT, count
from audit_geographic_repairs_by_passenger_d01 import INTERACTION, QUEUE, QUEUE_TAGS, RESIDUAL, TAGS, stable
from export_replicated_missing_receipts_d01 import NAME, replay
from map_new_models_across_all_shared_misses_d01 import OUT as COVERAGE
from replicate_missing_receipt_donors_d01 import OUT as REPAIR
from six_scored_releases_d01 import load as previous
from verify_zero_receipt_density_n29 import sha256

REPORT = ROOT / 'reports/nov23_matched_learning_curve/scored_missing_receipts_d01.json'


def load():
    ids, y, parent, known, late, common, _ = previous()
    with np.load(REPAIR/'actions.npz') as archive:
        np.testing.assert_array_equal(ids,archive['ids'])
        np.testing.assert_array_equal(y,archive['y'])
        np.testing.assert_array_equal(parent,archive['parent'])
        changes=archive['majority']
    with np.load(COVERAGE/'aligned.npz') as archive:
        np.testing.assert_array_equal(ids,archive['ids'])
        quiet=archive['previous']&archive['unchallenged']
    histories=((RESIDUAL,TAGS,'within_track'),(RESIDUAL,TAGS,'new_aligned'),
               (QUEUE,QUEUE_TAGS,'changed_only_actual'),(INTERACTION,TAGS,'interaction_new'))
    for folder,tags,key in histories:
        quiet &= ~stable(folder,tags,key,ids,y)
    n=len(y)
    directory=ART/NAME
    report=ROOT/'reports'/NAME
    manifest=json.loads((report/'manifest.json').read_text())
    receipt,=(report/'online_attempts').glob('*.json')
    record=json.loads(receipt.read_text())
    assert str(record['submission_ref'])=='59199611' and record['evaluation']['Status']=='COMPLETE'
    assert float(record['evaluation']['Public Score'])==.82651
    assert manifest['sha256']==record['file_sha256']==sha256(directory/'submission.csv')
    assert manifest['model_sha256']==sha256(directory/'inputs.npz')
    actual=pd.read_csv(directory/'submission.csv')
    np.testing.assert_array_equal(ids[n:],actual.PassengerId)
    with np.load(directory/'inputs.npz') as archive:
        np.testing.assert_array_equal(ids[n:],archive['ids'])
        np.testing.assert_array_equal(replay(archive)>=.5,actual.Transported)
    updated=parent^changes
    np.testing.assert_array_equal(updated[n:],actual.Transported)
    assert np.sum(known&(updated[:n]==y))==7148
    return ids,y,updated,known,late,common&~changes,quiet&~changes,quiet


def run():
    ids,y,b,known,late,agreement,quiet,old_quiet=load()
    _,_,parent,_,_,_,_=previous()
    n=len(y)
    wrong=y!=b[:n]
    def population(flag):
        return dict(errors=int((flag[:n]&known&wrong).sum()),
                    correct=int((flag[:n]&known&~wrong).sum()),test=int(flag[n:].sum()))
    report=dict(reference=59199611,previous=59194640,scored=.82651,local_correct=int((known&~wrong).sum()),
        local_rows=int(known.sum()),unanimous_across_seven=population(agreement),
        previous_unopposed_and_still_unopposed=population(quiet),
        corrections_in_previous_624=count(b[:n]!=parent[:n],known&old_quiet[:n],y!=parent[:n]),
        method='Replay saved aggregate decisions for all local rows and the exact scored CSV for test rows. '
               'Persistent cohort excludes the archived model and geography interventions before this release.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    run()
