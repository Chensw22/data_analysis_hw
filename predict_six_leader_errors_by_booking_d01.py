"""Forward replay of corrections on the entire six-release agreement population."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from age_hazard_evidence_n29 import FEES, ROOT
from inventory_support_model_disagreements_d01 import OUT
from six_scored_releases_d01 import load

REPORT = ROOT / 'reports/nov23_matched_learning_curve/predict_six_leader_errors_by_booking_d01.json'


def run():
    ids, y, incumbent, known, later, six, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f) for f in ('train.csv', 'test.csv')])
    np.testing.assert_array_equal(ids, frame.PassengerId)
    with np.load(OUT / 'aligned.npz') as saved:
        np.testing.assert_array_equal(saved['ids'], ids)
        objection = (saved['parent'][:, None] ^ saved['votes']) != incumbent[:, None]
    groups = frame.PassengerId.str[:4].astype(int).to_numpy()
    fees = frame[FEES].reset_index(drop=True)
    side = np.where(incumbent, 1, -1)[:, None]
    bills = np.log1p(fees.fillna(0)).to_numpy()
    votes = np.column_stack([incumbent, objection, objection * side])
    manifest = pd.get_dummies(frame[['HomePlanet', 'CryoSleep', 'Destination']].astype('string').fillna('?'),
                              dtype=float).to_numpy()
    context = np.column_stack([bills, fees.isna(), frame.Age.fillna(-1), manifest])
    designs = {'votes_only': votes, 'votes_and_manifest': np.column_stack([votes, context, context * side])}
    wrong = incumbent[:n] != y
    eligible = six & objection.any(1)
    # Keep all members of each order together, including when the stored late flag is partial.
    late_groups = np.unique(groups[:n][later & known])
    early = known & ~np.isin(groups[:n], late_groups)
    late = known & np.isin(groups[:n], late_groups)
    blocks = np.array_split(np.unique(groups[:n][early]), 4)
    partitions = {f'early_{k}': (early & (groups[:n] < block.min()), early & np.isin(groups[:n], block))
                  for k, block in enumerate(blocks[1:], 1)}
    partitions['reserved_late'] = (early, late)
    report = {}
    for tag, (train, valid) in partitions.items():
        assert not np.intersect1d(groups[:n][train], groups[:n][valid]).size
        t = np.flatnonzero(train & eligible[:n])
        q = np.flatnonzero(valid & eligible[:n])
        entry = dict(train=len(t), evaluated=len(q), errors=int(wrong[q].sum()))
        for name, design in designs.items():
            model = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=500))
            model.fit(design[t], wrong[t])
            predict = model.predict(design[q])
            entry[name] = dict(fixed=int(np.sum(predict & wrong[q])), harmed=int(np.sum(predict & ~wrong[q])))
        report[tag] = entry
    REPORT.write_text(json.dumps(dict(
        reference=59194640, partitions=report,
        method='Accept a challenge when regularized logistic regression predicts the incumbent is wrong. '
               'Evaluate cached out-of-fold base decisions; booking separation applies to the second-stage '
               'estimator. Earlier replay is in increasing booking order. Late orders never train any '
               'estimator here. This is not a fully nested refit of the six historical releases.'
    ), indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    run()
