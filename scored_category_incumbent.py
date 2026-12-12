"""Replay submission59755884; only fold4 has matching held predictions."""
import json
from pathlib import Path

import numpy as np

from kaggle_workflow import sha256
from online_iteration_d12 import replay
from scored_context_incumbent import verified_packet
from scored_sign_incumbent import load as load_previous

ROOT = Path(__file__).resolve().parent
NAME = 'proposal_d12_second_category_order_reversed'


def load():
    """Return IDs, labels, probabilities, available-held mask and later mask."""
    ids, y, _, expected_known, later = load_previous()
    prediction = np.full(len(ids), np.nan)
    n = len(y)
    packet, submitted = verified_packet(NAME, 'prediction_packet.npz', '59755884', '0.83703')
    with np.load(packet) as z:
        np.testing.assert_array_equal(z['ids'], ids[n:])
        prediction[n:] = replay(z)
    np.testing.assert_array_equal(submitted.PassengerId, ids[n:])
    np.testing.assert_array_equal(submitted.Transported, prediction[n:] >= .5)

    report = json.loads((ROOT/'reports/native_symmetry_d12/category_order_reversed.json').read_text())
    held = report['held_replay_packet']
    path = ROOT/held['path']
    assert sha256(path) == held['sha256']
    known = np.zeros(n, dtype=bool)
    with np.load(path) as z:
        q = z['q']
        assert (q >= 0).all() and (q < n).all() and len(np.unique(q)) == len(q)
        np.testing.assert_array_equal(z['ids'], ids[q])
        restored = replay(z)
        np.testing.assert_array_equal(restored, z['p'])
        prediction[q] = restored
        known[q] = True
    np.testing.assert_array_equal(known, expected_known)
    np.testing.assert_array_equal(np.isfinite(prediction[:n]), known)
    expected = report['held_fold4']
    assert int(known.sum()) == expected['rows']
    assert int(np.sum((prediction[:n][known] >= .5) == y[known])) == expected['correct_after']
    return ids, y, prediction, known, later


if __name__ == '__main__':
    ids, y, p, known, _ = load()
    print(json.dumps(dict(reference='59755884', public_score=.83703,
                          held_rows=int(known.sum()), test_rows=len(ids)-len(y),
                          held_correct=int(np.sum((p[:len(y)][known] >= .5) == y[known])),
                          unavailable_training_rows=int((~known).sum())), indent=2))
