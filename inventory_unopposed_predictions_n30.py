"""Audit where nine held-out models all sustain a correct or wrong production decision."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ART = ROOT / 'artifacts'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/inventory_unopposed_predictions_n30.json'
FEES = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']


def run():
    with np.load(ART / 'nov30_release_and_protocol_disagreement/aligned.npz') as a:
        ids, y, b, known = (a[k] for k in ('ids', 'y', 'reference', 'known'))
        ballots = a['votes'].sum(axis=0) >= 2
        quiet, contested = a['historical_quiet'], a['other_common']
    with np.load(ART / 'nov30_remaining_error_sources/aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'], ids)
        prior = a['still_unrecovered']
    with np.load(ART / 'nov30_tabicl_frozen_release_review/aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'], ids)
        p = a['probabilities']
        direct = ((p[:, :, 0] >= .5) != b).sum(axis=0) >= 2
        error = (p[:, :, 1] > .5).sum(axis=0) >= 2
    data = pd.concat([pd.read_csv(ROOT / 'data/raw' / f) for f in ('train.csv', 'test.csv')], ignore_index=True)
    np.testing.assert_array_equal(ids, data.PassengerId.to_numpy(str))
    n = len(y)
    paid = data[FEES].gt(0).to_numpy()
    retail = paid[:, [1, 2]].any(1)
    personal = paid[:, [0, 3, 4]].any(1)
    settled = ~ballots.any(axis=1)
    common = quiet | contested
    error_label = y != b[:n]
    def stats(mask):
        observed = mask[:n] & known
        return dict(labelled=int(observed.sum()), errors=int(error_label[observed].sum()),
                    correct=int((~error_label[observed]).sum()), test=int(mask[n:].sum()))
    def detail(mask):
        rows = {}
        for name, sub in dict(no_positive=~(retail | personal), retail_only=retail & ~personal,
                              personal_only=personal & ~retail, mixed=retail & personal).items():
            for is_positive in (False, True):
                rows[f'{name}_predicted_{int(is_positive)}'] = stats(mask & sub & (b == is_positive))
        assert all(sum(x[k] for x in rows.values()) == stats(mask)[k] for k in stats(mask))
        return rows
    regions = dict(all=np.ones(len(ids), bool), four_agree=common, historical_quiet=quiet,
                   historically_contested=contested, previously_unrecovered=prior)
    result = {}
    for name, region in regions.items():
        residual = region & settled
        result[name] = dict(before=stats(region), any_objection=stats(region & ~settled),
                            votes={str(j):stats(region & (ballots.sum(1) == j)) for j in range(10)},
                            unopposed=stats(residual), unopposed_by_receipt=detail(residual),
                            transformer_direct=stats(residual & direct), transformer_error=stats(residual & error),
                            still_unopposed=stats(residual & ~(direct | error)))
    result['method'] = ('A challenger objects if it disagrees in two of three booking allocations. '
                        'Each passenger is counted once. The four leaders are frozen scored versions. '
                        'Test counts are coverage only. Lack of an objection does not prove label noise.')
    REPORT.write_text(json.dumps(result, indent=2) + '\n')
    print({k: (r['unopposed'], r['still_unopposed']) for k, r in result.items() if k != 'method'})
    print(result['four_agree']['unopposed_by_receipt'])


if __name__ == '__main__':
    run()
