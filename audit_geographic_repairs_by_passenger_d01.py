"""Audit overlapping cabin hypotheses on every common error and matched correct controls."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import FEES, ROOT, count
from estimate_cabin_varying_receipt_effects_d01 import OUT as INTERACTION
from infer_track_aligned_cabin_residuals_d01 import OUT as RESIDUAL, TAGS
from map_new_models_across_all_shared_misses_d01 import OUT as PANEL
from measure_berth_allocation_process_d01 import OUT as QUEUE, TAGS as QUEUE_TAGS
from six_scored_releases_d01 import load

REPORT = ROOT / 'reports/nov23_matched_learning_curve/audit_geographic_repairs_by_passenger_d01.json'


def stable(folder, tags, key, ids, y):
    masks = []
    for name in tags:
        with np.load(folder / f'{name}.npz') as archive:
            np.testing.assert_array_equal(ids, archive['ids'])
            np.testing.assert_array_equal(y, archive['y'])
            masks.append(archive[key])
    return np.stack(masks).sum(0) >= 2


def run():
    ids, y, parent, known, later, same, _ = load()
    n = len(y)
    with np.load(PANEL / 'aligned.npz') as archive:
        np.testing.assert_array_equal(ids, archive['ids'])
        np.testing.assert_array_equal(parent, archive['parent'])
        quiet = archive['previous'] & archive['unchallenged']
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f) for f in ('train.csv', 'test.csv')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    fees = frame[FEES].gt(0).to_numpy()
    retail = fees[:, [1,2]].any(1)
    services = fees[:, [0,3,4]].any(1)
    groups = frame.PassengerId.str[:4]
    party_size = groups.map(groups.value_counts()).to_numpy()
    wrong = parent[:n] != y
    scopes = dict(all=np.ones(len(ids),bool), common=same, persistent=quiet,
                  persistent_zero_positive=quiet&~(retail|services)&parent,
                  persistent_mixed_negative=quiet&retail&services&~parent,
                  persistent_large_party=quiet&(party_size>=3))
    def stats(flag):
        return {name:dict(**count(flag[:n],known&mask[:n],wrong),
                          late=count(flag[:n],later&mask[:n],wrong),
                          test=int((flag[n:]&mask[n:]).sum()))
                for name,mask in scopes.items()}
    flags = {
        'local_other_orders': stable(RESIDUAL, TAGS, 'within_track', ids, y),
        'synchronized_other_tracks': stable(RESIDUAL, TAGS, 'new_aligned', ids, y),
        'allocation_activity': stable(QUEUE, QUEUE_TAGS, 'changed_only_actual', ids, y),
        'receipt_location_interaction': stable(INTERACTION, TAGS, 'interaction_new', ids, y),
    }
    degrees = np.stack(list(flags.values())).sum(0)
    total = stats(np.ones(len(ids),bool))
    union = stats(degrees>0)
    untouched = stats(degrees==0)
    for region in scopes:
        for key in ('fixed','harmed','test'):
            assert total[region][key] == union[region][key]+untouched[region][key]
    result = dict(reference=59194640, population=total, any_method=union, untouched=untouched,
                  two_or_more=stats(degrees>=2),
                  individual={key:stats(flag) for key,flag in flags.items()},
                  method='Each of four source actions is fixed before comparing them and requires matching '
                         'results in two of three booking splits. The union and intersection are diagnostic. '
                         'Fixed/harmed in untouched/population mean current wrong/right decisions, and test '
                         'counts do not imply known labels.')
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    for section in ('any_method','two_or_more','untouched'):
        print(section,result[section])


if __name__ == '__main__':
    run()
