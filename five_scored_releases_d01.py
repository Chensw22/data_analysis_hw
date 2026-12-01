"""Align the fifth scored release with all earlier leaders and their common errors."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import ART, ROOT
from export_receipt_and_consensus_review_n30 import NAME


def load():
    with np.load(ART/'nov30_release_and_protocol_disagreement/aligned.npz') as a:
        ids, y, previous, known, later = (a[k] for k in ('ids', 'y', 'reference', 'known', 'later'))
        four = a['historical_quiet'] | a['other_common']
        opposed = (a['votes'].sum(0) >= 2).any(1)
    with np.load(ART/'nov30_replicate_low_confidence_roster_vote/aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'], ids)
        unchanged_family = (a['before'] & a['votes'].all(0)).any(0)
    with np.load(ART/'nov30_audit_next_primary_candidate/aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'], ids)
        np.testing.assert_array_equal(a['parent'], previous)
        receipt = a['occurrence_control_real_disputes_both_reconfirm']
    flip = unchanged_family | receipt
    current = previous ^ flip
    n = len(y)
    official = pd.read_csv(ART/NAME/'submission.csv')
    np.testing.assert_array_equal(official.PassengerId, ids[n:])
    np.testing.assert_array_equal(official.Transported, current[n:])
    evaluation = json.loads((ROOT/'reports'/NAME/'followup_result.json').read_text())
    assert evaluation['ref'] == '59142971' and evaluation['score'] == .82534
    assert known.sum() == 8532 and (known & (current[:n] == y)).sum() == 7131
    same = four & ~flip
    return ids, y, current, known, later, same, same & ~opposed


if __name__ == '__main__':
    ids, y, decision, known, later, agree, hard = load()
    for title, mask in [('five', agree), ('five_and_nine', hard)]:
        train = mask[:len(y)] & known
        print(title, int(train.sum()), int((decision[:len(y)][train] != y[train]).sum()), int(mask[len(y):].sum()))
