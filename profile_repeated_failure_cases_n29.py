"""Describe which natural passenger records distinguish helpful and harmful repeated objections."""
import json

import numpy as np
import pandas as pd

from adjudicate_tied_release_objections_n29 import evidence
from age_hazard_evidence_n29 import FEES, ROOT
from tied_cabin_age_releases_n29 import data


def strata(frame):
    fees = frame[FEES]
    cabin = frame.Cabin.str.split('/', expand=True)
    expense = fees.gt(0).sum(axis=1)
    total = fees.sum(axis=1, min_count=1)
    return {
        'booking_size': frame.PassengerId.str[:4].map(frame.PassengerId.str[:4].value_counts()).clip(upper=3),
        'planet': frame.HomePlanet, 'destination': frame.Destination,
        'sleep': frame.CryoSleep, 'deck': cabin[0], 'side': cabin[2],
        'age': pd.cut(frame.Age, [-1, 12, 17, 29, 49, 100]),
        'positive_services': expense.clip(upper=3),
        'total_spend': pd.cut(total, [-1, 0, 500, 1000, 2000, np.inf]),
        'largest_service': fees.fillna(0).idxmax(axis=1).where(expense.gt(0), 'none'),
        'receipt_missing': fees.isna().any(axis=1)
    }


def run():
    frame, y, g, ids, folds, conf, base, masks, solo, agree = data()
    n = len(y)
    paid = frame[FEES].gt(0).any(axis=1).to_numpy()
    objection = {tag: evidence(tag, base[tag], ids, y, conf, paid, solo)[0][:n, 0] for tag in folds}
    common = (base['random'][:n] == base['ordered'][:n])
    for tag in folds:
        common &= masks[tag]['hard'] & agree[tag][:n]
    flag = common & objection['random'] & objection['ordered']
    wrong = base['random'][:n] != y
    fields = strata(frame)
    fields['parent_decision'] = pd.Series(base['random'][:n])
    summary = {}
    for key, series in fields.items():
        vals = series.iloc[:n].astype('string').fillna('missing').to_numpy()
        rows = {}
        for v in np.unique(vals):
            group = vals == v
            sel = flag & group
            rows[v] = dict(fixed=int((sel & wrong).sum()), harmed=int((sel & ~wrong).sum()),
                           all_shared_errors=int((group & common & wrong).sum()))
        assert sum(r['fixed'] for r in rows.values()) == int((flag & wrong).sum())
        summary[key] = rows
        print(key, [(k, r['fixed'], r['harmed']) for k, r in rows.items()], flush=True)
    directory = ROOT / 'reports/nov23_matched_learning_curve'
    (directory / 'profile_repeated_failure_cases.json').write_text(json.dumps({
        'population': int(common.sum()), 'original_errors': int((common & wrong).sum()),
        'repeated_objections': int(flag.sum()), 'distinct_bookings': int(len(np.unique(g[flag]))),
        'interpretation': 'Exploratory marginal counts, overlapping features and reused labels. Every corrected and harmed passenger counts once per field.',
        'fields': summary}, indent=2) + '\n')


if __name__ == '__main__':
    run()
