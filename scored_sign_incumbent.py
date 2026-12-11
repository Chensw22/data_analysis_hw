"""Replay scored submission 59682644; only fold4 has matching held predictions."""
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from kaggle_workflow import sha256
from online_iteration_d11 import odds, replay
from scored_context_incumbent import verified_packet
from scored_partner_incumbent import load as load_previous

ROOT = Path(__file__).resolve().parent
NAME = 'proposal_d11_antithetic_feature_signs'


def load():
    """Return IDs, labels, probabilities, available-held mask and later mask.

    Unknown training predictions remain NaN. The available-held mask covers
    1,033 fold4 passengers, not the previous model's 8,532 held passengers.
    """
    ids, y, previous, _, later = load_previous()
    mids, my, members, _, _ = load_members()
    np.testing.assert_array_equal(mids, ids)
    np.testing.assert_array_equal(my, y)
    n = len(y)
    prediction = np.full(len(ids), np.nan)
    packet, submitted = verified_packet(NAME, 'prediction_packet.npz', '59682644', '0.83680')
    with np.load(packet) as z:
        np.testing.assert_array_equal(z['ids'], ids[n:])
        np.testing.assert_array_equal(z['parent'], previous[n:])
        np.testing.assert_array_equal(z['members'], members[:, n:])
        prediction[n:] = replay(z)
    np.testing.assert_array_equal(submitted.PassengerId, ids[n:])
    np.testing.assert_array_equal(submitted.Transported, prediction[n:] >= .5)

    report = json.loads((ROOT/'reports/antithetic_feature_signs_d11/results.json').read_text())
    known = np.zeros(n, dtype=bool)
    for relative, fingerprint in report['resources']['pilot']['sources_sha256'].items():
        path = ROOT/relative
        assert sha256(path) == fingerprint
        with np.load(path) as z:
            q = z['q']
            np.testing.assert_array_equal(z['ids'], ids[q])
            if not len(q):
                continue
            np.testing.assert_array_equal(z['labels'], y[z['support']])
            assert (q < n).all() and not known[q].any()
            assert not np.intersect1d(ids[q].astype('U4'), ids[z['support']].astype('U4')).size
            paired = expit((odds(z['old'])+odds(z['p']))/2)
            prediction[q] = replay(dict(parent=previous[q], old=z['old'], new=paired,
                                        members=members[:, q], weight=.5, recipe='four_members'))
            known[q] = True
    np.testing.assert_array_equal(known, later)
    np.testing.assert_array_equal(np.isfinite(prediction[:n]), known)
    expected = report['pilot']['production']
    assert int(known.sum()) == expected['rows']
    assert int(np.sum((prediction[:n][known] >= .5) == y[known])) == expected['correct_after']
    return ids, y, prediction, known, known & later


if __name__ == '__main__':
    ids, y, p, known, later = load()
    print(json.dumps(dict(reference='59682644', public_score=.83680,
                          held_rows=int(known.sum()), test_rows=len(ids)-len(y),
                          held_correct=int(np.sum((p[:len(y)][known]>=.5)==y[known])),
                          unavailable_training_rows=int((~known).sum())), indent=2))
