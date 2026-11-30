"""Count distinct shared errors recovered by six challengers and the collateral changes on correct labels."""
from itertools import combinations
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT
from audit_shared_failure_directions_n29 import test_consensus
from remaining_shared_misses_after_panels_n29 import repeated_objections
from three_tied_releases_n30 import data


def restore(folder, tag, fold, ids, y, eligible):
    n = len(y)
    for k in range(9):
        t = np.flatnonzero(fold != k)
        q = np.flatnonzero((fold == k) & eligible[:n]) if k < 8 else n + np.flatnonzero(eligible[n:])
        path = ART/folder/(f'{tag}_{k}.npz' if k < 8 else 'test.npz')
        with np.load(path) as z:
            np.testing.assert_array_equal(z['ids'], ids[q])
            expected = t[eligible[t]] if not eligible.all() else t
            np.testing.assert_array_equal(z['t'], expected)
            np.testing.assert_array_equal(z['labels'] if 'labels' in z else z['y'], y[expected])
            if k == 0:
                out = np.zeros((len(ids), *z['scores'].shape[1:]))
            out[q] = z['scores']
    return out


def opinion_panels(f, y, ids, folds, base, active, paid):
    known = np.ones(len(ids), bool)
    opinions = []
    for tag, fold in folds.items():
        side = np.where(base[tag], -1., 1.)
        def read(directory, population=known):
            return restore('nov30_'+directory, tag, fold, ids, y, population)
        scores = {
            'age': read('matched_age_response_surface')[:, 1],
            'receipt_density': read('joint_receipt_kernel_density')[:, :, 1].mean(1),
            'cross_service': read('transport_between_dominant_services', paid)[:, 2],
            'receipt_exchange': read('matched_receipt_context_swaps', paid)[:, 2],
            'spatial': read('spatial_correlation_matched_misses')[:, :, 3].mean(1),
            'manifest_tree': read('receipt_conditioned_manifest_trees')[:, :, 2].mean(1)}
        applicable = dict(age=f.Age.notna().to_numpy(), receipt_exchange=paid, cross_service=paid,
                          spatial=f.Cabin.notna().to_numpy())
        opinions.append(np.column_stack([active & applicable.get(k, known) & (z*side > 0) for k,z in scores.items()]))
    return list(scores), opinions


def run():
    f, y, g, ids, folds, conf, base, masks, solo, same = data()
    n = len(y)
    core, old = repeated_objections(f, y, ids, folds, conf, base, masks, solo, same)
    test = test_consensus(f, y, ids) & same['random'][n:]
    active = np.r_[core, test]
    fees = f[FEES].fillna(0).to_numpy()
    paid = fees.max(1) > 0
    personal = paid & np.isin(fees.argmax(1), [0, 3, 4])
    wrong = base['random'][:n] != y
    names, opinions = opinion_panels(f, y, ids, folds, base, active, paid)
    local = opinions[0][:n] & opinions[1][:n]
    np.testing.assert_array_equal(opinions[0][n:], opinions[1][n:])
    final = opinions[0][n:]
    votes = local.sum(1)
    row = lambda flag, region: {'fixed':int((flag & region & wrong).sum()), 'harmed':int((flag & region & ~wrong).sum())}
    groups = dict(historical=core, previously_unchallenged=core & ~old.any(1),
        no_positive_charge=core & ~paid[:n], personal=core & personal[:n], retail=core & paid[:n] & ~personal[:n])
    result = {}
    for label, region in groups.items():
        methods = {k:dict(repeated=row(local[:, j], region), exclusive=row(local[:, j] & (votes == 1), region))
                   for j, k in enumerate(names)}
        thresholds = {str(k):row(votes >= k, region) for k in range(1, len(names)+1)}
        result[label] = dict(passengers=int(region.sum()), errors=int((wrong & region).sum()), methods=methods,
                             at_least=thresholds, unreached=int((region & wrong & (votes == 0)).sum()))
    pairs = {}
    for a, b in combinations(range(len(names)), 2):
        key = names[a]+'+'+names[b]
        pairs[key] = dict(local=row(local[:, a] & local[:, b], core), test_full_fit=int((final[:, a] & final[:, b]).sum()))
    result['pairs'] = pairs
    result['method'] = ('Fixed direct decisions. Count a held passenger only when the same challenger opposes the reference '
        'under both grouped validations. All six were assessed on the same historical consensus; inapplicable methods abstain. '
        'Exclusive means exactly one of these six. Test intersections use full-data fits with no test labels. Correctable '
        'coverage is descriptive and does not identify in advance which objections are correct.')
    (ROOT/'reports/nov23_matched_learning_curve/broad_rescue_overlap_n30.json').write_text(json.dumps(result,indent=2)+'\n')
    print([(k, result[k]['errors'], result[k]['at_least']['1'],result[k]['at_least']['2'],result[k]['unreached']) for k in groups],flush=True)
    print('positive pairs',[(k,v) for k,v in pairs.items() if v['local']['fixed']>v['local']['harmed']],flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
