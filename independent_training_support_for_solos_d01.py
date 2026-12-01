"""Measure reproducible objections from disjoint training orders for every solo passenger."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from age_hazard_evidence_n29 import ART, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from inventory_support_model_disagreements_d01 import OUT as CHALLENGERS
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from six_scored_releases_d01 import load

OUT = ART / 'dec01_independent_training_support_for_solos'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/independent_training_support_for_solos_d01.json'


def run():
    ids, y, incumbent, known, later, six, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f) for f in ('train.csv', 'test.csv')],
                      ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    np.testing.assert_array_equal(frame.Transported.iloc[:n].astype(bool), y)
    groups = frame.PassengerId.str[:4].to_numpy()
    solo = ~pd.Series(groups).duplicated(keep=False).to_numpy()
    features = np.column_stack(matrices(frame))
    early = ~np.isin(groups[:n], np.unique(groups[:n][later]))
    fold = allocation(groups, 'd01-solo-evaluation-14783', 4)
    source = allocation(groups, 'd01-five-disjoint-banks-37039', 5)
    late = np.isin(groups, np.unique(groups[:n][later]))
    outputs = np.full((len(ids), 2, 5), np.nan)
    fit_sizes = {}
    for k in range(5):
        # Give test solos the full early learning pool, as for reserved later orders.
        if k == 4:
            query = (np.arange(len(ids)) >= n) | late
        else:
            query = ~late & (fold == k) & (np.arange(len(ids)) < n)
        ask = np.flatnonzero(solo & query)
        learn = np.flatnonzero(early & ((fold[:n] != k) if k < 4 else True))
        assert not np.isin(groups[ask], groups[learn]).any()
        banks = [learn[source[learn] == j] for j in range(5)]
        fit_sizes[str(k)] = [len(b) for b in banks]
        for j, single in enumerate(banks):
            complement = learn[source[learn] != j]
            assert not np.isin(groups[single], groups[complement]).any()
            for scale, rows in enumerate([single, complement]):
                outputs[ask, scale, j] = boost().fit(features[rows], y[rows]).predict_proba(features[ask])[:, 1]
    assert np.isfinite(outputs[solo]).all() and np.isnan(outputs[~solo]).all()
    with np.load(CHALLENGERS / 'aligned.npz') as data:
        np.testing.assert_array_equal(data['ids'], ids)
        unchanged = ((data['votes'] ^ data['parent'][:, None]) == incumbent[:, None]).all(axis=1)
    wrong = y != incumbent[:n]
    probabilities = np.where(incumbent[:, None, None], 1 - outputs, outputs)
    votes = (probabilities > .5).sum(axis=2)
    scopes = dict(solo=solo, six_agree=solo & six, six_and_five_methods_agree=solo & six & unchanged)
    actions = dict(any_bank=votes[:, 0] >= 1, majority_banks=votes[:, 0] >= 3, all_banks=votes[:, 0] == 5,
                   all_complements=votes[:, 1] == 5, independent_split_pairs=((votes[:, 0] == 5) & (votes[:, 1] == 5)))
    def summarize(mask, action):
        edit = mask & action
        return dict(**count(edit[:n], known, wrong), later=count(edit[:n], known & later, wrong),
                    test=int(edit[n:].sum()))
    report = {}
    for name, mask in scopes.items():
        available = known & mask[:n]
        late_rows = available & later
        # Genuine out-of-sample risk ordering even where none of the ten learners object.
        risk = probabilities[solo].mean((1, 2))
        rank = {}
        aligned_risk = np.zeros(len(ids))
        aligned_risk[solo] = risk
        for key, rows in [('all', available), ('later', late_rows)]:
            rank[key] = float(roc_auc_score(wrong[rows], aligned_risk[:n][rows]))
        priority = {}
        for fraction in (.10, .25):
            threshold = np.quantile(aligned_risk[:n][early & available], 1 - fraction)
            selected = late_rows & (aligned_risk[:n] >= threshold)
            priority[str(fraction)] = dict(
                threshold=float(threshold), errors=int((selected & wrong).sum()),
                correct=int((selected & ~wrong).sum()), all_late_errors=int((late_rows & wrong).sum()))
        report[name] = dict(population=summarize(mask, np.ones(len(ids), bool)),
                            risk_auc=rank, late_priority_using_early_cutoffs=priority,
                            rules={r: summarize(mask, a) for r, a in actions.items()})
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'aligned.npz', ids=ids, y=y, p=outputs, solo=solo, fold=fold, source=source)
    REPORT.write_text(json.dumps(dict(reference=59194640, bank_sizes=fit_sizes, scopes=report,
        method='Five disjoint training-order banks and five larger complements. Each small bank has no '
               'order in common with its respective large complement. Large complements overlap one another. '
               'Four outer booking folds for early queries; all held late bookings excluded from every fit. '
               'Incumbent and earlier challenger decisions used for scoring only. Risk AUC measures ranking '
               'and does not imply a majority of correctly changed decisions.'), indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    run()
