"""Measure which incumbent mistakes three independent model designs could correct."""
import json

import numpy as np

from age_hazard_evidence_n29 import ART, ROOT, count
from coupled_service_champion_n29 import data


def load(folder, tag, ids, labels):
    with np.load(ART / ('nov29_' + folder) / 'aligned.npz') as cache:
        np.testing.assert_array_equal(cache['ids'], ids)
        np.testing.assert_array_equal(cache['y'], labels)
        return cache[tag]


def votes(tag, ids, y, ref):
    # One ballot per design. Require internal replicas to agree before dissenting.
    bills = load('continuous_bill_constraints', tag, ids, y)[:, 1::2]
    subtype = load('supervised_view_type_reliability', tag, ids, y)[:, :, 2]
    tables = load('pure_service_interaction', tag, ids, y)[:, :, :, 0].mean(1)
    return np.column_stack([((logits >= 0) != ref[:, None]).all(1)
                            for logits in (bills, subtype, tables)])


def run():
    _, y, _, ids, folds, _, base, masks, _ = data()
    n = len(y)
    report = {}
    for tag in folds:
        ballot = votes(tag, ids, y, base[tag])
        wrong = base[tag][:n] != y
        encoded = ballot @ np.array([1, 2, 4])
        rows = {}
        policies = {format(code, '03b'): encoded == code for code in range(8)}
        policies.update(any=ballot.any(1), majority=ballot.sum(1) >= 2, unanimous=ballot.all(1))
        for name, flagged in policies.items():
            row = {scope: count(flagged[:n], m, wrong) for scope, m in masks[tag].items()}
            row['test_rows'] = int(flagged[n:].sum())
            rows[name] = row
        assert sum(rows[format(c, '03b')]['hard']['fixed'] for c in range(8)) == (wrong & masks[tag]['hard']).sum()
        report[tag] = rows
        print(tag, [(k, rows[k]['hard'], rows[k]['all']) for k in ('000', 'any', 'majority', 'unanimous')])
    out = ROOT / 'reports/nov23_matched_learning_curve/complementary_error_coverage.json'
    out.write_text(json.dumps(dict(bit_order='tables,subtype,continuous_bills', results=report), indent=2) + '\n')


if __name__ == '__main__':
    run()
