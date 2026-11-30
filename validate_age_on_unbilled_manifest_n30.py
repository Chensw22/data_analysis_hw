"""Test whether a manifest model can corroborate reversals caused by age in zero-charge records."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, FEES, count
from audit_shared_failure_directions_n29 import test_consensus
from corroborate_spending_exception_models_n30 import read
from remaining_shared_misses_after_panels_n29 import repeated_objections
from three_tied_releases_n30 import data


def rules(age, graph, parent):
    side = np.where(parent, -1., 1.)
    prior, actual = (age[:, :2] * side[:, None]).T
    _, shared, separate = (graph * side[:, None, None]).mean(1).T
    reversal = (actual > 0) & (prior <= 0)
    return dict(age_alone=reversal, either_graph=reversal & ((shared > 0) | (separate > 0)),
                both_graphs=reversal & (shared > 0) & (separate > 0),
                all_graph_fits=reversal & (graph[:, :, 1:] * side[:, None, None] > 0).all(axis=(1, 2)),
                strengthened_by_dependencies=reversal & (shared > 0) & (separate > 0) &
                    (np.minimum(shared, separate) > graph[:, :, 0].mean(1) * side))


def run():
    f, y, g, ids, folds, conf, base, masks, solo, same = data()
    n = len(y)
    observed = f.Age.notna().to_numpy()
    zero = ~f[FEES].gt(0).any(axis=1).to_numpy()
    core, old = repeated_objections(f, y, ids, folds, conf, base, masks, solo, same)
    hard = test_consensus(f, y, ids)
    report = {}
    for tag, fold in folds.items():
        raw = [read(tag, fold, ids, directory, 'scores', np.ones(len(ids), bool)) for directory in
               ['nov30_matched_age_response_surface', 'nov30_receipt_conditioned_manifest_trees']]
        parent = base[tag]
        rows = {}
        for variant, proposed in rules(*raw, parent).items():
            rows[variant] = {}
            for region, select in [('all', np.ones(len(ids), bool)), ('no_positive_charge', zero)]:
                flag = proposed & observed & same[tag] & select
                row = {s:count(flag[:n], m, parent[:n] != y) for s, m in
                       dict(all=masks[tag]['all'], new_orders=masks[tag]['new_orders'], common=core,
                            unchallenged=core & ~old.any(1)).items()}
                row['test'] = int(flag[n:].sum())
                row['historical_consensus_test'] = int((flag[n:] & hard).sum())
                rows[variant][region] = row
        print(tag, [(k, v['no_positive_charge']['all'], v['no_positive_charge']['new_orders'],
            v['no_positive_charge']['test']) for k, v in rows.items()], flush=True)
        report[tag] = rows
    report['method'] = ('New analysis after observing a positive age-only contrast on orders absent from the older '
        'archive but a weaker whole-sample result. Check if an age-induced reversal is supported by two manifest '
        'structures fitted within comparable receipts. Both predictors use age, so their votes are correlated. '
        'The full roster provides a control for narrowing the population to passengers without visible charges.')
    (ROOT/'reports/nov23_matched_learning_curve/age_on_unbilled_manifest_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    with threadpool_limits(2):
        run()
