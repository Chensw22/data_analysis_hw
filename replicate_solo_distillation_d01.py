"""Replicate the fixed distillation rule on all solo passengers with larger fit pools."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from distill_disagreement_between_manifest_views_d01 import OUT as PREVIOUS, designs, fit_fold
from scored_missing_receipts_d01 import load

OUT = ART / 'dec01_replicate_solo_distillation'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/replicate_solo_distillation_d01.json'
TAGS = ('solo-distill-73037', 'solo-distill-62503')


def specific(predictions, parent, solo):
    native, agreement, mean, distilled = (predictions[:, :4] >= .5).T
    return solo & (native == parent) & (mean == parent) & (agreement == parent) & (distilled != parent)


def run():
    ids, y, parent, known, late, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{name}.csv') for name in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    np.testing.assert_array_equal(frame.Transported.iloc[:n], y)
    group = frame.PassengerId.str[:4].to_numpy()
    views, strata = designs(frame)
    solo = ~frame.PassengerId.str[:4].duplicated(keep=False).to_numpy()
    early = ~np.isin(group[:n], group[:n][late])
    external = np.arange(n, len(ids))
    with np.load(PREVIOUS / 'aligned.npz') as packet:
        for key, value in (('ids', ids), ('y', y), ('parent', parent)):
            np.testing.assert_array_equal(packet[key], value)
        original = [specific(packet[f'predictions_{i}'], parent, solo) for i in range(3)]
        old = np.count_nonzero(original, axis=0) >= 2
        np.testing.assert_array_equal(old, packet['calibration_specific'] & solo)
    scopes = dict(solo=known & solo[:n], common=known & solo[:n] & common[:n],
                  persistent=known & solo[:n] & persistent[:n], later=late & solo[:n])
    wrong = parent[:n] != y

    def score(v):
        return {k: count(v[:n], mask, wrong) for k, mask in scopes.items()} | {'test': int(v[n:].sum())}

    OUT.mkdir(exist_ok=True)
    fresh, records = [], {}
    for tag in TAGS:
        fold = allocation(group[:n], tag, 6)
        pred = np.full((len(ids), 5), np.nan)
        for k in range(7):
            train = np.flatnonzero(early & (fold != k))
            query = np.flatnonzero((fold == k) & solo[:n]) if k < 6 else external[solo[external]]
            # Replay the same unlabeled pool composition, including the held-out non-solo rows.
            unlabeled = np.union1d(external, np.flatnonzero(fold == k))
            pred[query], selected = fit_fold(views, strata, group, y, train, query, unlabeled, 31415 + 17 * len(fresh) + k)
            print(tag, k, selected, flush=True)
        np.testing.assert_array_equal(np.isfinite(pred).all(1), solo)
        new = specific(pred, parent, solo)
        fresh.append(new)
        records[tag] = dict(new=score(new), on_original=score(new & old))
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, fold=fold, p=pred, supported=new)
    policies = dict(original=old, original_and_one=old & (fresh[0] | fresh[1]), original_and_both=old & fresh[0] & fresh[1],
                    majority_of_five=np.count_nonzero([*original, *fresh], axis=0) >= 3)
    report = dict(reference=59199611, replications=records, policies={k: score(v) for k, v in policies.items()},
                  method='Repeat the fixed calibration-specific rule in two six-fold partitions on all solo '
                         'passengers. Student and teacher feature views, unlabeled pool composition, '
                         'sample weights, and four decisions match the original scheme. Later booking outcomes '
                         'remain excluded from fitting. The new whole-booking partitions change early training '
                         'support for local rows; test models vary the calibration split and model seed and '
                         'continue to use the same early labeled training pool.')
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    np.savez_compressed(OUT / 'aligned.npz', ids=ids, y=y, parent=parent, **policies)
    print(report, flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
